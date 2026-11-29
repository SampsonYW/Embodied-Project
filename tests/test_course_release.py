import pytest

from embodied_project.strategies.control import course_release as release
from embodied_project.strategies.control.observation_conditions import scene_record


@pytest.mark.parametrize("task,expected",[
    ("lift","da1c227985639846f3218d758ca1c1f1f2c40ea7d696e2bf8b9417579ad4823a"),
    ("stack","8fd8897ed78733732dc0705b3c32ecbabdeeb22f59ddb1f6f4d348789d3fb95a"),
    ("sort","db25ad04606720d30990f0e336845e44c6b8dbbf8c4c1861a01925d6d94c34cd")])
def test_generic_versioned_camera_recipe_matches_release_and_historical_draws(task,expected):
    from embodied_project.evaluation.config import configure_suite,episodes
    for condition,token in (("normal","native_course_rgb_nominal_v1"),("strong","native_course_rgb_full_v1")):
        case=dict(name="baseline" if condition=="normal" else "strong_observation",camera_profile=token)
        cfg=configure_suite({"jobs":[dict(task=task,controller="scripted",seeds=[31001,31002],cases=[case])]})
        for ep in episodes(cfg["jobs"][0]):
            assert ep["perturbation"] == scene_record(task,ep["seed"],condition)
            if ep["seed"]==31001 and condition=="strong":
                assert release.fingerprint(ep["perturbation"])==expected
        for extra in (dict(cases=[dict(case,robot={"action_noise_std_rad":.003})]),dict(grid=[2,1]),dict(max_steps=2),
                      dict(cases=[dict(case,randomization={"cube_yaw_deg":[-3,3]})])):
            with pytest.raises(ValueError):
                configure_suite({"jobs":[cfg["jobs"][0]|extra]})


@pytest.mark.parametrize("task",release.TASKS)
def test_paired_native_course_has_only_camera_effects_and_disjoint_protected_panels(task):
    normal, strong = (scene_record(task, 11, c) for c in release.CONDITIONS)
    assert normal["robot"] == strong["robot"] == {"action_noise_std_rad":0.}
    assert normal["scene"] == strong["scene"] == {}
    assert not normal["mounts"] and not normal["images"]
    assert set(strong["mounts"]) == set(strong["images"])
    assert set(strong["mounts"]) == ({"front","left_wrist","right_wrist"} if task == "sort" else {"front","right_wrist"})
    assert strong == scene_record(task,11,"strong") and strong != scene_record(task,14,"strong")
    assert set(release.strong(release.BLIND[task],50)).isdisjoint(
        seed for start in release.SCREEN.values() for seed in release.strong(start,48))
    assert len(release.strong(release.BLIND[task],50)) == 50


def test_declared_order_breaks_ties_and_known_training_domains_are_excluded():
    candidates = [{"id":"original_bc"},{"id":"early"},{"id":"late"}]
    def score(total,strong):
        return dict(total_successes=total,strong={"successes":strong})
    assert release.select_task("stack",candidates,{c["id"]:score(22,11) for c in candidates}) == candidates[0]
    assert release.select_task("sort",candidates,{"original_bc":score(3,1),"early":score(3,2),"late":score(3,2)}) == candidates[1]
    assert release.select_task("sort",candidates,{"original_bc":score(4,1),"early":score(3,3),"late":score(1,1)}) == candidates[0]
    assert release.select_task("lift",candidates,{}) == candidates[0]
    with pytest.raises(ValueError,match="training domain"):
        release.check_exposure({"training_seed_domains":[[10,10]]},{19},"source")
    with pytest.raises(ValueError,match="reserved"):
        release.check_exposure({"format":release.FORMAT,"panels":{"blind":{"lift":[19]}}},{19},"other release")


def test_six_separate_workbench_reports_resume_and_reject_bad_physical_pair(tmp_path, monkeypatch):
    root, out = tmp_path, tmp_path/"outputs/trial"
    frozen = out/"release"
    frozen.mkdir(parents=True)
    (frozen/"course_policy.py").write_bytes(release.ENTRY.encode())
    selected = {t:dict(id="original_bc",controller="metric_stack" if t=="stack" else "metric_contact",
                       sha256=t,weights_sha256=t,actor="actor.pt",assets={},controls={},task=t,prefix_identity=None)
                for t in release.TASKS}
    panels = {t:list(range(200+i*200,350+i*200,3)) for i,t in enumerate(release.TASKS)}
    data = dict(format=release.FORMAT,selected=selected,panels={"screen":{},"blind":panels},common={},environment={},
                conditions={"normal":"default","strong":"camera-only"},blind_milestones=list(release.MILESTONES),
                standalone_entry_sha256=release.digest(frozen/"course_policy.py"))
    release.write_json(frozen/"deployment.json",data)
    monkeypatch.setattr(release,"verify",lambda *args:None)
    calls=[]
    def sample(seed):
        task,condition=release._task,release._condition
        calls.append((task,condition,seed))
        item=release._items[0]
        effects=scene_record(task,seed,condition)
        eid=f"{task}--{effects['name']}--x0-y0-s{seed}"
        relative=f"trajectories/{eid}.npz"
        trace=release._traces/relative
        trace.parent.mkdir(exist_ok=True,parents=True)
        trace.write_bytes(str(seed).encode())
        state={"seed":seed,"initial_joints":[0.]}
        cams=scene_record(task,seed,"strong")["mounts"]
        success=seed%2==0
        return [dict(task=task,seed=seed,case=effects["name"],episode_id=eid,layout_id=f"x0-y0-s{seed}",cell=[0,0],
                     steps=2,status="success" if success else "failure",metrics={"success":success},
                     course_success=success,termination_reason="success" if success else "grasp_missed",trajectory=relative,
                     candidate=item["id"],actor_sha256=item["sha256"],weights_sha256=item["weights_sha256"],
                     camera_mounts={camera:[condition] for camera in cams},perturbation=effects,
                     world=dict(state=state,sha256=release.fingerprint(state)))]
    monkeypatch.setattr(release,"run_case",sample)
    release.blind(root,out,"lift","normal",10,"cpu",1)
    assert len(calls)==10
    release.blind(root,out,"lift","normal",25,"cpu",1)
    assert len(calls)==25
    release.blind(root,out,"lift","normal",10,"cpu",1)
    assert len(calls)==25
    for task in release.TASKS:
        for condition in release.CONDITIONS:
            release.blind(root,out,task,condition,50,"cpu",1)
    assert len(calls)==300
    result=release.read(release.summary(root,out))
    assert result["complete"] and set(result["completed"].values())=={50}
    reports=list((root/"outputs/evaluation").glob("*/run.json"))
    assert len(reports)==6
    assert all(release.read(p)["planned"]==50 and len((p.parent/"episodes.jsonl").read_text().splitlines())==50 for p in reports)
    from embodied_project.experiments.runs import list_runs, read_run
    displayed=list_runs(root,("e",))
    assert len(displayed)==6 and all(r["state"]=="completed" for r in displayed)
    for p in reports:
        run=read_run(root,"e~"+p.parent.name)
        assert run["rerunnable"] and run["request"]["selection"]=={} and run["request"]["provenance"]["source_id"]==run["id"]
        assert run["config"]["jobs"][0]["grid"]==[1,1] and run["config"]["jobs"][0]["frozen_release"]["sha256"]==result["deployment_sha256"]
        assert all(row["source_id"]==row["trajectory_id"] and row["execution_state"]=="completed" for row in run["episodes"])
    release.blind(root,out,"lift","strong",50,"cpu",1)
    assert len(calls)==300
    p=out/"blind/lift/strong/episodes"/f"{panels['lift'][0]}.json"
    modified=release.read(p)
    state=modified["rows"][0]["world"]
    state["state"]["initial_joints"]=[1.]
    state["sha256"]=release.fingerprint(state["state"])
    release.write_json(p,modified)
    with pytest.raises(ValueError,match="Nominal physics"):
        release.summary(root,out)


def test_workbench_reruns_the_frozen_native_policy_and_images_on_a_known_layout(tmp_path):
    """Exercise the HTTP rerun, background worker and native simulator on an old development seed."""
    import json
    import os
    import shutil
    from time import monotonic, sleep
    import numpy as np
    from embodied_project.data.trajectory import Trajectory
    from embodied_project.experiments.manifest import create_manifest
    from embodied_project.experiments.process import alive
    from embodied_project.experiments.runs import read_run
    from embodied_project.strategies.control.release_assets import common_files, copy_manifest, freeze_candidate
    from embodied_project.workbench.server import create_app
    from embodied_project.workspace import PROJECT_ROOT

    task,seed = "lift",184200002
    source = release.outputs(PROJECT_ROOT,task)
    if not (PROJECT_ROOT/source).is_file():
        pytest.skip("The original local Lift release is unavailable")
    root, folder = tmp_path, tmp_path/"outputs/published/release"
    runtime = folder/"runtime"
    (root/"configs").mkdir()
    shutil.copyfile(PROJECT_ROOT/"configs/plugins.yaml",root/"configs/plugins.yaml")
    files = common_files(PROJECT_ROOT)
    copy_manifest(PROJECT_ROOT,runtime,files)
    item = freeze_candidate(PROJECT_ROOT,runtime,task,"bc",{"actor":source},set())
    deployment = folder/"deployment.json"
    release.write_json(deployment,dict(format=release.FORMAT,common=files,selected={task:item}))
    ref = dict(manifest=deployment.relative_to(root).as_posix(),sha256=release.digest(deployment))
    client = create_app(root).test_client()
    for condition in ("normal","strong"):
        native = root/"outputs/evaluation"/("known-"+condition)
        native.mkdir(parents=True)
        key = "e~"+native.name
        provenance = dict(frozen_release=ref,deployment_sha256=ref["sha256"],task=task,actor_sha256=item["sha256"],source_id=key)
        job = release.job_spec(item,runtime,[seed],condition,"cpu",release=ref)
        create_manifest(native,"evaluation",{"jobs":[job]},planned=1,provenance=provenance)
        release.setup_worker(runtime,task,[item],"cpu",native,condition)
        original, = release.run_case(seed)
        (native/"episodes.jsonl").write_text(json.dumps(original)+"\n",encoding="utf-8")
        release.write_json(native/"run-state.json",dict(state="completed",workers=1,completed=1,planned=1))
        selected = {} if condition=="normal" else {"episode_ids":[original["episode_id"]]}
        submitted = client.post(f"/api/runs/{key}/rerun",json=selected)
        assert submitted.status_code==202,submitted.json
        new = submitted.json["id"]
        rerun = root/"outputs/evaluation"/new.split("~")[1]
        deadline = monotonic()+90
        while monotonic()<deadline:
            result = read_run(root,new)
            if result["state"] in ("completed","error","interrupted"):
                break
            sleep(.2)
        assert result["state"]=="completed",(rerun/"run.log").read_text(errors="replace")
        row, = result["episodes"]
        assert result["request"]["selection"]==selected and result["request"]["provenance"]==provenance
        assert result["request"]["parent"]==key and row["physical_reset_sha256"]==original["world"]["sha256"]
        for k in ("metrics","steps","status","termination_reason","perturbation","initial_positions_m",
                  "initial_cube_yaw_deg","initial_joint_position_rad","camera_mounts"):
            assert row[k]==original[k]
        a,b = Trajectory.load(native/original["trajectory"]),Trajectory.load(rerun/row["trajectory"])
        assert a.metadata["pose_replay"]==b.metadata["pose_replay"]
        for key in ("times","states","actions","executed"):
            np.testing.assert_allclose(getattr(a,key),getattr(b,key),atol=1e-7,rtol=0)
        for name in a.paths:
            np.testing.assert_allclose(a.paths[name],b.paths[name],atol=1e-7,rtol=0)
        # Windows retains the worker's open stdout handle until Python finishes unloading SAPIEN.
        if os.name=="nt":
            pid = release.read(rerun/"process.json")["pid"]
            while alive(pid) and monotonic()<deadline:
                sleep(.1)
