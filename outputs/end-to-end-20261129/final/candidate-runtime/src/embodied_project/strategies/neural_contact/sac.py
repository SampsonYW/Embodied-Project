"""Twin-Q SAC for the six commands issued by the learned contact controller."""
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.sac import TwinQ
from embodied_project.strategies.metric_contact import FORMAT as METRIC_FORMAT
from embodied_project.workspace import write_json
from .model import FORMAT as DIRECT_FORMAT, FRAME_SIZE, HISTORY
from .sampler import Collectors, controller_contract


class Replay:
    """Store both actual causal windows. History may reset between arms and skills."""

    def __init__(self, capacity):
        self.widths = (HISTORY*FRAME_SIZE, 6, 1, HISTORY*FRAME_SIZE, 1)
        self.values = np.empty((capacity, sum(self.widths)), np.float32)
        self.cursor = self.size = 0

    def add(self, rows):
        if not rows:
            return
        windows, actions, rewards, following, discounts, _ = zip(*rows, strict=True)
        n = len(rows)
        batch = np.concatenate((np.reshape(windows, (n,-1)), actions, np.reshape(rewards, (n,1)),
                                np.reshape(following, (n,-1)), np.reshape(discounts, (n,1))), axis=1)
        capacity = len(self.values)
        keep = min(n, capacity)
        self.values[(self.cursor + np.arange(n-keep, n)) % capacity] = batch[-keep:]
        self.cursor = (self.cursor+n) % capacity
        self.size = min(capacity, self.size+n)

    def sample(self, rng, count, device):
        data = torch.as_tensor(self.values[rng.integers(self.size, size=count)], device=device)
        w, a, r, nxt, discount = data.split(self.widths, dim=1)
        return w.reshape(-1,HISTORY,FRAME_SIZE), a, r[:,0], nxt.reshape(-1,HISTORY,FRAME_SIZE), discount[:,0]


def soft_target(rewards, discounts, next_q, log_probability, alpha):
    """The collector supplies gamma**physics_steps, or zero at absorption."""
    return rewards + discounts*(torch.minimum(*next_q) - alpha*log_probability)


class Learner:
    def __init__(self, actor, learning_rate, tau, initial_alpha, bc_weight=0.):
        self.actor = actor.train()
        device = next(actor.parameters()).device
        self.q = TwinQ(FRAME_SIZE*HISTORY, 6).to(device)
        self.target_q = deepcopy(self.q).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=learning_rate)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=learning_rate)
        self.log_alpha = torch.tensor(math.log(initial_alpha), device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        self.tau, self.bc_weight = tau, bc_weight

    def update(self, batch, demo=None):
        window, action, reward, following, discount = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            next_action, next_logp = self.actor.sample(following)
            target = soft_target(reward, discount, self.target_q(following.flatten(1), next_action), next_logp, alpha)
        qa, qb = self.q(window.flatten(1), action)
        q_loss = F.mse_loss(qa, target) + F.mse_loss(qb, target)
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        q_grad = nn.utils.clip_grad_norm_(self.q.parameters(), 10., error_if_nonfinite=True)
        self.q_opt.step()
        self.q.requires_grad_(False)
        chosen, logp = self.actor.sample(window)
        q_value = torch.minimum(*self.q(window.flatten(1), chosen))
        actor_loss = (alpha*logp - q_value).mean()
        bc_loss = torch.zeros((), device=window.device)
        if demo is not None:
            bc_loss = F.smooth_l1_loss(self.actor(demo[0]), demo[1])
        self.actor_opt.zero_grad(set_to_none=True)
        (actor_loss + self.bc_weight*bc_loss).backward()
        actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), 10., error_if_nonfinite=True)
        self.actor_opt.step()
        self.q.requires_grad_(True)
        alpha_loss = -(self.log_alpha*(logp.detach()-6.)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for target_param, param in zip(self.target_q.parameters(), self.q.parameters(), strict=True):
                target_param.lerp_(param, self.tau)
        values = torch.stack([q_loss, actor_loss, bc_loss, alpha, -logp.mean(), q_value.mean(),
                              (qa-target).abs().mean(), actor_grad, q_grad]).detach()
        return values


LOSS_KEYS = ("critic_loss", "actor_sac_loss", "demo_loss", "alpha", "sample_entropy", "policy_q",
             "mean_absolute_td_error", "actor_grad_norm", "critic_grad_norm")
STATE_FORMAT = "neural_contact_sac_training_state_v1"
COUNTERS = ("round", "environment_steps", "actor_decisions", "replay_transitions", "optimizer_updates",
            "episodes", "successes", "scheduled_draws")


def actor_hash(actor):
    signature = sha256()
    for name, tensor in actor.state_dict().items():
        signature.update(name.encode()+b"\0")
        signature.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return signature.hexdigest()


def _atomic_torch_save(value, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
        pending = Path(temp.name)
    try:
        torch.save(value,pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _save_training_state(output, contract, actor_receipt, learner, replay, generators, sampled, completed, credit,
                         totals, recent, device):
    pointer = output/"training-state.json"
    generation = json.loads(pointer.read_bytes())["generation"]+1 if pointer.is_file() else 0
    path = output/f"training-state-{generation%2}.pt"
    state = dict(format=STATE_FORMAT, contract=contract, actor_artifact_sha256=actor_receipt["artifact_sha256"],
        actor_weights_sha256=actor_receipt["weights_sha256"], critic=learner.q.state_dict(),
        target_critic=learner.target_q.state_dict(), actor_optimizer=learner.actor_opt.state_dict(),
        critic_optimizer=learner.q_opt.state_dict(), alpha_optimizer=learner.alpha_opt.state_dict(),
        log_alpha=learner.log_alpha.detach().cpu(), replay_size=replay.size, replay_cursor=replay.cursor,
        replay=torch.from_numpy(replay.values[:replay.size].copy()), update_credit=credit, totals=totals,
        recent_success=list(recent), sampled_layouts=sorted(sampled), completed_layouts=sorted(completed),
        cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
        numpy_rng={name:json.dumps(r.bit_generator.state) for name,r in generators.items()})
    _atomic_torch_save(state,path)
    record = dict(format=STATE_FORMAT, generation=generation, file=path.name, sha256=digest(path), contract=contract,
        actor_file=actor_receipt["file"], actor_artifact_sha256=state["actor_artifact_sha256"],
        actor_weights_sha256=state["actor_weights_sha256"], lifetime=totals, replay_size=replay.size,
        replay_cursor=replay.cursor, scheduled_layouts=len(sampled), update_credit=credit)
    write_json(path.with_suffix(".json"),record)
    if not (output/"training-state.pt").exists():
        _atomic_torch_save(dict(format=STATE_FORMAT+"_pointer", manifest=pointer.name),output/"training-state.pt")
    write_json(pointer,record)
    return dict(file=path.name, manifest=pointer.name, sha256=record["sha256"], actor_file=record["actor_file"])


def _restore_training_state(path, contract, initial_actor_sha, learner, replay, generators, device, allow_schedule_change=False):
    path = Path(path).resolve()
    manifest = path if path.suffix==".json" else path.with_suffix(".json")
    record = json.loads(manifest.read_bytes())
    if path.name in ("training-state.pt","training-state.json") or path.suffix==".json":
        if record.get("file") not in ("training-state-0.pt","training-state-1.pt"):
            raise ValueError("Invalid SAC training-state slot")
        path = manifest.parent/record["file"]
    if record.get("format") != STATE_FORMAT or record.get("sha256") != digest(path):
        raise ValueError("SAC training-state artifact checksum or format mismatch")
    if record.get("actor_artifact_sha256") != initial_actor_sha or record.get("actor_weights_sha256") != actor_hash(learner.actor):
        raise ValueError("SAC training state does not match this final actor checkpoint")
    previous = record.get("contract", {})
    changed = {k for k in previous.keys() | contract.keys() if previous.get(k) != contract.get(k)}
    allowed = {"learning_rate", "bc_weight"} if allow_schedule_change else set()
    if allow_schedule_change and (not previous.get("bc_weight") or not contract["bc_weight"]):
        allowed.add("demo_cache_sha256")
    if changed - allowed:
        changed = sorted(changed - allowed)
        raise ValueError(f"SAC resume contract differs in {', '.join(changed)}")
    state = torch.load(path,map_location="cpu",weights_only=True)
    if any(state.get(k)!=record.get(k) for k in ("format","contract","actor_artifact_sha256","actor_weights_sha256")):
        raise ValueError("SAC training-state manifest differs from state contents")
    size, cursor, values = state["replay_size"], state["replay_cursor"], state["replay"]
    capacity = len(replay.values)
    if (not 0<=size<=capacity or not 0<=cursor<capacity or (size<capacity and cursor!=size)
            or values.dtype!=torch.float32 or values.shape!=(size,sum(replay.widths))):
        raise ValueError("Invalid saved SAC replay ring")
    totals = state["totals"]
    sampled, completed = set(state["sampled_layouts"]), set(state["completed_layouts"])
    first, span = contract["seed_start"], contract["seed_span"]
    if (set(totals)!=set(COUNTERS) or any(type(v) is not int or v<0 for v in totals.values())
            or len(sampled)!=len(state["sampled_layouts"]) or any(not first<=s<first+span for s in sampled)
            or not completed<=sampled or len(completed)>totals["episodes"] or len(sampled)>totals["scheduled_draws"]
            or not math.isfinite(state["update_credit"]) or state["update_credit"]<0):
        raise ValueError("Invalid SAC progress counters, layout history, or update credit")
    learner.q.load_state_dict(state["critic"])
    learner.target_q.load_state_dict(state["target_critic"])
    learner.actor_opt.load_state_dict(state["actor_optimizer"])
    learner.q_opt.load_state_dict(state["critic_optimizer"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"].to(device))
    learner.alpha_opt.load_state_dict(state["alpha_optimizer"])
    if "learning_rate" in changed:
        for optimizer in (learner.actor_opt, learner.q_opt, learner.alpha_opt):
            for group in optimizer.param_groups:
                group["lr"] = contract["learning_rate"]
    replay.values[:size] = values.numpy()
    replay.size, replay.cursor = size, cursor
    for name,r in generators.items():
        r.bit_generator.state = json.loads(state["numpy_rng"][name])
    torch.set_rng_state(state["cpu_rng"])
    if device.type=="cuda":
        torch.cuda.set_rng_state(state["cuda_rng"],device)
    changes = {k: {"from": previous.get(k), "to": contract[k]} for k in sorted(changed)}
    return totals, sampled, completed, state["update_credit"], state["recent_success"], record["sha256"], changes


def training_seed(rng, seen, first, span):
    level = len(seen)%3
    start = first + (level-first)%3
    options = 1 + (first+span-1-start)//3
    while True:
        seed = start + 3*int(rng.integers(options))
        if seed not in seen:
            seen.add(seed)
            return seed


class OngoingLayouts:
    """Cover the finite training domain, then continue stratified sampling inside it."""
    def __init__(self, rng, seen, first, span, drawn):
        self.rng, self.seen, self.drawn = rng, seen, drawn
        self.starts = [first+(i-first)%3 for i in range(3)]
        self.sizes = [1+(first+span-1-s)//3 for s in self.starts]
        self.counts = [0]*3
        self.lowest = self.starts.copy()
        for s in seen:
            self.counts[s%3] += 1

    def draw(self):
        level = self.drawn%3
        self.drawn += 1
        if len(self.seen) == sum(self.sizes):
            return self.starts[level] + 3*int(self.rng.integers(self.sizes[level]))
        while self.counts[level] == self.sizes[level]:
            level = (level+1)%3
        for _ in range(16):
            seed = self.starts[level] + 3*int(self.rng.integers(self.sizes[level]))
            if seed not in self.seen:
                break
        else:
            while self.lowest[level] in self.seen:
                self.lowest[level] += 3
            seed = self.lowest[level]
        self.seen.add(seed)
        self.counts[level] += 1
        return seed


def training_demos(path, device, *, policy_meta=None):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"].item())) if "metadata" in data else {}
        contract = str(data["action_contract"].item()) if "action_contract" in data else meta.get("action_contract")
        expected = policy_meta["format"] if policy_meta else DIRECT_FORMAT
        if contract is not None and contract != expected:
            raise ValueError("Demonstration and SAC action contracts differ")
        if expected != DIRECT_FORMAT:
            if contract != expected or meta.get("action_contract") != expected:
                raise ValueError("Local residual SAC requires demonstrations labeled relative to the actual nominal")
            if expected == METRIC_FORMAT:
                from embodied_project.strategies.metric_contact import feedback as stage_control
                if (not stage_control.same_recorded_controls(policy_meta,meta) or
                        ("retry_monitor_sha256" in data and str(data["retry_monitor_sha256"].item())!=
                         stage_control.recorded_retry_fingerprint(meta))):
                    raise ValueError("Collect the SAC demonstration anchor under the selected stage controls and retry rule")
            actor_model, _, _ = controller_contract(expected)
            if (any(meta.get(key) != policy_meta[key] for key in
                    ("task", "vision_sha256", "planner_sha256", "camera_stride")) or
                    not np.array_equal(np.asarray(meta.get("action_limits_rad"), dtype=np.float32),
                                       actor_model.LOCAL_LIMITS)):
                raise ValueError("Local residual demonstration task, sources or output limits differ")
        inputs, labels = ("windows", "actions") if expected == METRIC_FORMAT else ("train_obs", "train_actions")
        w = torch.as_tensor(data[inputs], device=device, dtype=torch.float32)
        a = torch.as_tensor(data[labels], device=device, dtype=torch.float32)
    if (w.ndim != 3 or tuple(w.shape[1:]) != (HISTORY,FRAME_SIZE) or a.shape != (len(w),6)
            or not len(w) or not torch.isfinite(w).all() or not torch.isfinite(a).all() or a.abs().max() > 1.0001):
        raise ValueError("Invalid neural contact demonstration cache")
    return w, a


def train(root, initial_actor, output, *, seconds, workers=6, seed=419, device="cuda", collector_device="cpu",
          batch_size=128, warmup=512, updates_per_decision=.25, replay_capacity=50000, action_noise=.003,
          learning_rate=1e-4, gamma=.99, tau=.005, initial_alpha=.01, seed_start=100000, seed_span=600000,
          stop_file=None, demo_cache=None, bc_weight=0., shaping_weight=.5, save_training_state=False,
          resume_training_state=None, checkpoint_interval_seconds=300, allow_schedule_change=False, source_bc_sha256=None,
          feedback=None,retry_monitor_sha256=None):
    """Return summary.json. Independent deterministic evaluation is performed outside this clock."""
    if ((seconds is not None and (not np.isfinite(seconds) or seconds<=0))
            or not np.isfinite(checkpoint_interval_seconds) or checkpoint_interval_seconds<=0
            or workers<1 or batch_size<1 or min(warmup,replay_capacity)<1
            or replay_capacity<max(warmup,batch_size) or not 0<gamma<=1 or not 0<tau<=1 or initial_alpha<=0
            or learning_rate<=0 or updates_per_decision<=0 or action_noise<0 or seed_span<3*workers
            or bc_weight<0 or (bc_weight>0 and demo_cache is None)):
        raise ValueError("Invalid neural contact SAC training budget or hyperparameters")
    root, initial_actor, output = Path(root).resolve(), Path(initial_actor).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    stop_file = Path(stop_file) if stop_file is not None else output/"stop.request"
    start = monotonic()
    deadline = start + seconds if seconds is not None else float("inf")
    device = torch.device(device)
    torch.manual_seed(seed)
    if device.type == "cpu":
        torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    layouts_rng, actions_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    generators = dict(replay=rng, layouts=layouts_rng, actions=actions_rng)
    # Both actor classes have identical tensor shapes with different action meanings.
    # Dispatch before loading weights, including for every collector and saved checkpoint.
    from .checkpoint import policy_module as checkpoint_policy_module
    policy_module = checkpoint_policy_module(initial_actor)
    actor, meta = policy_module.load_actor(initial_actor, device=device)
    fmt = meta["format"]
    controls={}
    if feedback is not None or meta.get("feedback") or retry_monitor_sha256 is not None:
        if fmt != METRIC_FORMAT:
            raise ValueError("Stage feedback requires a metric policy")
        from embodied_project.strategies.metric_contact.feedback import control_fields
        controls=control_fields(meta["task"],meta,feedback,retry_monitor_sha256=retry_monitor_sha256)
        meta.pop("retry_monitor_sha256",None)
        meta.update(controls)
        if not controls["feedback"]:
            controls={}
    actor_model, _, _ = controller_contract(fmt)
    vision = policy_module.detector_path(root,meta)
    meta["vision"] = vision.relative_to(root).as_posix() if vision.is_relative_to(root) else str(vision)
    planner_sha = digest(root/"configs"/"policies"/(meta["task"]+".json"))
    if meta.get("planner_sha256") is not None and meta["planner_sha256"] != planner_sha:
        raise ValueError("Initial actor and rollout planners differ")
    meta["planner_sha256"] = planner_sha
    parent = digest(initial_actor)
    demos = training_demos(demo_cache, device, policy_meta=meta) if bc_weight else None
    replay = Replay(replay_capacity)
    learner = Learner(actor, learning_rate, tau, initial_alpha, bc_weight)
    options = dict(seconds=seconds, workers=workers, seed=seed, device=str(device), collector_device=collector_device,
        batch_size=batch_size, warmup=warmup, updates_per_decision=updates_per_decision,
        replay_capacity=replay_capacity, action_noise=action_noise, learning_rate=learning_rate, gamma=gamma,
        tau=tau, initial_alpha=initial_alpha, seed_start=seed_start, seed_span=seed_span, bc_weight=bc_weight,
        demo_cache=str(demo_cache) if demo_cache else None, shaping_weight=shaping_weight)
    phases = (1,2,3,5,6) if fmt == DIRECT_FORMAT else actor_model.PHASES
    active_phases = [p for p in phases if meta["task"] != "lift" or p <= 3]
    limits = actor_model.ACTION_LIMITS if fmt == DIRECT_FORMAT else actor_model.LOCAL_LIMITS
    contract = dict(task=meta["task"], action_contract=fmt, observation_schema=meta["schema"],
        planner_sha256=planner_sha, vision_sha256=meta["vision_sha256"], camera_stride=meta["camera_stride"],
        gamma=gamma, tau=tau, initial_alpha=initial_alpha, learning_rate=learning_rate, shaping_weight=shaping_weight,
        action_noise=action_noise, batch_size=batch_size, warmup=warmup, updates_per_decision=updates_per_decision,
        replay_capacity=replay_capacity, bc_weight=bc_weight, demo_cache_sha256=digest(Path(demo_cache)) if bc_weight else None,
        seed_start=seed_start, seed_span=seed_span, seed=seed, device_backend=device.type,
        workers=workers, collector_device=str(collector_device), reward="course_success_plus_discounted_geometry_v1")
    if fmt == METRIC_FORMAT:
        contract["course_time_limit"] = "absorbing failure at the course horizon"
        contract["source_bc_sha256"] = source_bc_sha256
        contract.update(controls)
    contract = json.loads(json.dumps(contract))
    prior = dict.fromkeys(COUNTERS,0)
    sampled, completed, credit, previous_recent, restored_sha = set(), set(), 0., [], None
    schedule_changes = {}
    if resume_training_state is not None:
        prior, sampled, completed, credit, previous_recent, restored_sha, schedule_changes = _restore_training_state(
            resume_training_state,contract,parent,learner,replay,generators,device,allow_schedule_change)
    output.mkdir(parents=True, exist_ok=False)
    persist = bool(save_training_state or seconds is None)
    periodic = persist or resume_training_state is not None
    write_json(output/"config.json", dict(**options, initial_actor=str(initial_actor), initial_actor_sha256=parent,
        save_training_state=persist, checkpoint_interval_seconds=checkpoint_interval_seconds if periodic else None,
        resume_training_state=str(resume_training_state) if resume_training_state else None,
        restored_state_sha256=restored_sha, previous_totals=prior, resume_contract=contract, schedule_changes=schedule_changes,
        task=meta["task"], action_contract=fmt, actor_parameters=sum(p.numel() for p in actor.parameters()),
        camera_stride=meta["camera_stride"], task_neural_phases=active_phases,
        action_reference="measured_joint_position" if fmt == DIRECT_FORMAT else "nominal_planner_command",
        action_limits_rad=np.asarray(limits).tolist(),
        sensor="front and active-wrist RGB, metric bundle" if fmt == METRIC_FORMAT else "front and active-wrist RGB, deployed detector",
        collection="stochastic tanh Gaussian",
        critic_input="same real observation window and issued six-axis normalized action",
        reward="course success + shaping_weight * (gamma * next potential - current potential)",
        partial_episodes_in_replay=False, optimizer="SAC with BC anchor" if bc_weight else "SAC"))
    snapshots, scheduled_here, completed_here = {}, set(), set()
    recent = deque(previous_recent,maxlen=50)
    recent_segment = deque(maxlen=50)
    env_steps = decisions = transitions = updates = episodes = successes = rounds = draws = 0
    losses = None
    latest_state = None
    layout_sampler = OngoingLayouts(layouts_rng,sampled,seed_start,seed_span,prior["scheduled_draws"])

    def cumulative():
        local = (rounds,env_steps,decisions,transitions,updates,episodes,successes,draws)
        return {k:prior[k]+v for k,v in zip(COUNTERS,local,strict=True)}

    def snapshot(name):
        path = output/f"actor-{name}.pt"
        actor_model.save_actor(path, actor, task=meta["task"], vision=meta["vision"], vision_sha256=meta["vision_sha256"],
                               stage="sac", parent_sha256=parent, planner_sha256=planner_sha, camera_stride=meta["camera_stride"],
                               **controls)
        snapshots[name] = dict(file=path.name, artifact_sha256=digest(path), weights_sha256=actor_hash(actor), lifetime=cumulative(),
            elapsed=monotonic()-start, optimizer_updates=updates, environment_steps=env_steps, actor_decisions=decisions)

    def save_state(name):
        nonlocal latest_state
        latest_state = _save_training_state(output,contract,snapshots[name],learner,replay,generators,sampled,
                                            completed,credit,cumulative(),recent,device)

    def progress():
        return dict(round=rounds, elapsed=monotonic()-start, environment_steps=env_steps, actor_decisions=decisions,
            replay_transitions=transitions, optimizer_updates=updates, replay_size=replay.size, episodes=episodes,
            successes=successes, completed_unique_layouts=len(completed_here), scheduled_unique_layouts=len(scheduled_here),
            scheduled_draws=draws, repeat_draws_this_segment=draws-len(scheduled_here),
            lifetime=cumulative(), lifetime_scheduled_unique_layouts=len(sampled), lifetime_completed_unique_layouts=len(completed),
            lifetime_repeated_draws=prior["scheduled_draws"]+draws-len(sampled),
            collection_mode="stochastic", recent_collection_success=float(np.mean(recent_segment)) if recent_segment else None,
            lifetime_recent_collection_success=float(np.mean(recent)) if recent else None,
            **(dict(zip(LOSS_KEYS, losses.detach().cpu().tolist(), strict=True)) if losses is not None else {}))

    snapshot("initial")
    collectors = Collectors(workers, root, meta, collector_device, gamma, action_noise, shaping_weight, stop_file)
    next_interval = 1

    def update_from_credit():
        nonlocal losses, updates, credit
        while credit>=1 and monotonic()<deadline and not stop_file.is_file():
            batch = replay.sample(rng,batch_size,device)
            demo = None
            if demos is not None:
                ids = torch.randint(len(demos[0]), (batch_size,), device=device)
                demo = demos[0][ids], demos[1][ids]
            losses = learner.update(batch,demo)
            updates += 1
            credit -= 1
            if seconds is not None and "middle" not in snapshots and monotonic()-start >= seconds/2:
                snapshot("middle")

    try:
        with (output/"metrics.jsonl").open("x", encoding="utf-8") as metrics, \
                (output/"episodes.jsonl").open("x", encoding="utf-8") as events:
            print(json.dumps(progress()), file=metrics, flush=True)
            update_from_credit()
            while monotonic()<deadline and not stop_file.is_file():
                ongoing = seconds is None or resume_training_state is not None or persist
                if not ongoing and len(sampled)+workers > seed_span-2:
                    break
                parameters = {k: v.detach().cpu().numpy() for k,v in actor.state_dict().items()}
                layouts = [layout_sampler.draw() if ongoing else training_seed(layouts_rng,sampled,seed_start,seed_span)
                           for _ in range(workers)]
                scheduled_here.update(layouts)
                draws += workers
                jobs = [(prior["optimizer_updates"]+updates, parameters, layout,
                         int(actions_rng.integers(2**31)), deadline, True) for layout in layouts]
                results = collectors.collect(*jobs)
                added = 0
                for rows, result in results:
                    print(json.dumps(dict(result, round=rounds+1,lifetime_round=prior["round"]+rounds+1)), file=events)
                    env_steps += result["steps"]
                    decisions += result["decisions"]
                    if not result["partial"]:
                        replay.add(rows)
                        added += len(rows)
                        recent.append(result["success"])
                        recent_segment.append(result["success"])
                        completed.add(result["seed"])
                        completed_here.add(result["seed"])
                        successes += int(result["success"])
                        episodes += 1
                events.flush()
                transitions += added
                if replay.size >= max(warmup,batch_size):
                    credit += added*updates_per_decision
                    update_from_credit()
                rounds += 1
                if seconds is not None and "middle" not in snapshots and monotonic()-start >= seconds/2:
                    snapshot("middle")
                interval_record = {}
                if periodic and monotonic()-start >= next_interval*checkpoint_interval_seconds:
                    index = max(next_interval,int((monotonic()-start)//checkpoint_interval_seconds))
                    name = f"interval-{index:04d}"
                    snapshot(name)
                    if persist:
                        save_state(name)
                    interval_record = dict(checkpoint=name,checkpoint_artifact=snapshots[name],training_state=latest_state)
                    next_interval = index+1
                print(json.dumps(dict(progress(),**interval_record)), file=metrics, flush=True)
    finally:
        collectors.close()
    snapshot("final")
    if persist:
        save_state("final")
    result = dict(**progress(), action_contract=fmt, checkpoints=snapshots, stopped=stop_file.is_file(), budget_seconds=seconds,
                  training_state=latest_state, restored_state_sha256=restored_sha,
                  parameters_changed=snapshots["initial"]["weights_sha256"] != snapshots["final"]["weights_sha256"])
    write_json(output/"summary.json", result)
    return output/"summary.json"
