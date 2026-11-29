"""Fit a 96x128 two-camera residual on frozen Stack alignment estimates from student roll-ins."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import json

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.metric_contact import stack_alignment_rgb as rgb
from embodied_project.strategies.metric_contact import stack_alignment_vision as align
from embodied_project.strategies.metric_contact.stack_alignment_fit import epoch_fit
from embodied_project.workspace import PROJECT_ROOT,write_json
from . import policy,student_alignment_fit as feature_fit
from .student_alignment_collect import FORMAT as DATA_FORMAT


class RawScenes:
    """Read each compressed physical shard once. Keep full-resolution uint8 pixels on disk."""

    def __init__(self,data,split,seeds,protocol,scratch):
        self.maps={}
        self.empty=[]
        receipts=[feature_fit.read(data/"receipts"/f"{s}.json") for s in seeds]
        self.n=sum(row["exposures"] for row in receipts)
        if not self.n:
            raise ValueError(f"No actual exposures on {split} scenes")
        columns={k:[] for k in ("target","ready","phase","tick","seed","strength","old_xyz","old_ready_probability","q")}
        try:
            for k in ("front_rgb","wrist_rgb"):
                self.maps[k]=np.lib.format.open_memmap(scratch/f"{k}.npy",mode="w+",dtype=np.uint8,shape=(self.n,3,*IMAGE_HW))
            pos=0
            for seed,row in zip(seeds,receipts,strict=True):
                path=data/f"{split}/scene-{seed:010d}.npz"
                if row["seed"]!=seed or row["split"]!=split or row["sha256"]!=digest(path):
                    raise ValueError(f"Invalid physical receipt or shard digest at {path}")
                with np.load(path,allow_pickle=False) as f:
                    info=json.loads(str(f["receipt"].item()))
                    if (str(f["format"].item())!=DATA_FORMAT or str(f["bc_sha256"].item())!=protocol["bc_sha256"]
                            or str(f["alignment_sha256"].item())!=protocol["sources"]["alignment"]
                            or str(f["split"].item())!=split or info["seed"]!=seed or info["condition_sha256"]!=row["condition_sha256"]):
                        raise ValueError(f"RGB supervision points to a different exposure source at {path}")
                    step=f["step"]
                    size=len(step)
                    if size!=row["exposures"] or np.any(np.diff(step)<=0):
                        raise ValueError(f"Missing or repeated physical RGB frames at {path}")
                    if size==0:
                        self.empty.append(seed)
                        continue
                    for k,store in self.maps.items():
                        pixels=f[k]
                        if pixels.shape!=(size,3,*IMAGE_HW) or pixels.dtype!=np.uint8:
                            raise ValueError(f"Invalid RGB pixels in {path}")
                        store[pos:pos+size]=pixels
                    for k in ("target","ready","phase","tick","old_xyz","old_ready_probability","q"):
                        arr=f[k]
                        if len(arr)!=size or not np.isfinite(arr).all():
                            raise ValueError(f"Invalid sensor or physical field {k} in {path}")
                        columns[k].append(arr)
                    columns["seed"].append(np.full(size,seed,np.int64))
                    columns["strength"].append(np.full(size,row["strength"],np.float32))
                    pos+=size
            self.meta={k:np.concatenate(blocks) for k,blocks in columns.items()}
            if pos!=self.n or any(len(v)!=pos for v in self.meta.values()):
                raise ValueError("RGB and target rows have different lengths")
            for store in self.maps.values():
                store.flush()
        except BaseException:
            self.close()
            raise

    def batch(self,ids,device):
        tensors=[torch.from_numpy(v[ids]).to(device) for v in
                 (self.maps["front_rgb"],self.maps["wrist_rgb"],self.meta["q"],self.meta["old_xyz"],self.meta["old_ready_probability"])]
        return rgb.RGBInputs(*tensors)

    def close(self):
        for store in self.maps.values():
            store._mmap.close()
        self.maps.clear()


def validate_manifest(data,bc,meta,source):
    manifest=data/"protocol.json"
    protocol=feature_fit.read(manifest)
    if (protocol["format"]!=DATA_FORMAT or protocol["bc_sha256"]!=digest(bc)
            or any(protocol["sources"][k]!=meta[k+"_sha256"] for k in ("prefix","vision","alignment"))):
        raise ValueError("RGB data and original Stack BC use different frozen sources")
    seeds=protocol["seeds"]
    earlier=set(source["split_seeds"]["training"])|set(source["split_seeds"]["validation"])
    if set(seeds["training"])&set(seeds["validation"]) or (set(seeds["training"])|set(seeds["validation"]))&earlier:
        raise ValueError("RGB fitting requires new, disjoint training and validation layouts")
    complete=feature_fit.read(data/"summary.json")
    if any(complete[k]["layouts"]!=len(seeds[k]) or len(set(seeds[k]))!=len(seeds[k]) for k in ("training","validation")):
        raise ValueError("Missing or duplicate collection layout receipts")
    return protocol,digest(manifest)


def fit(a):
    if min(a.epochs,a.steps_per_epoch,a.batch_size)<1 or a.learning_rate<=0:
        raise ValueError("Expected a positive RGB optimization schedule")
    root=a.root.resolve()
    bc,data,out=(root/a.bc).resolve(),(root/a.data).resolve(),(root/a.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ("metrics.jsonl","bc.pt","alignment.pt")):
        raise FileExistsError(f"Choose a new RGB fit output: {out}")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    _,meta=policy.load_actor(bc,task="stack")
    source=torch.load(policy.source_path(root,meta,"alignment"),map_location="cpu",weights_only=True)
    if meta["stage"]!="metric_stack_physical_bc" or source.get("format")!=align.FORMAT or source.get("schema")!=align.SCHEMA:
        raise ValueError("The RGB residual expects the original frozen Stack placement BC and its feature-based head")
    protocol,manifest_sha=validate_manifest(data,bc,meta,source)
    seeds=protocol["seeds"]
    train_ids,tuning_ids=feature_fit.split_training(seeds["training"],rng)
    model=rgb.RGBResidualHead().to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=1e-4)
    best=best_state=None
    started=monotonic()
    settings=dict(epochs=a.epochs,steps_per_epoch=a.steps_per_epoch,batch_size=a.batch_size,learning_rate=a.learning_rate,seed=a.seed)
    with TemporaryDirectory(prefix=".pixel-cache-",dir=out) as tmp,ExitStack() as owned:
        def load(name,split,ids):
            directory=Path(tmp)/name
            directory.mkdir()
            dataset=RawScenes(data,split,ids,protocol,directory)
            owned.callback(dataset.close)
            return dataset

        train=load("fit","training",train_ids)
        tuning=load("selection","training",tuning_ids) if tuning_ids else None
        natural,draw=feature_fit.sampling(train.meta)
        if tuning is not None:
            baseline_tuning=feature_fit.geometry_metrics(tuning.meta,tuning.meta["old_xyz"],tuning.meta["old_ready_probability"])["score"]
        else:
            baseline_tuning=None
        with (out/"metrics.jsonl").open("x",encoding="utf-8") as stream:
            for epoch in range(1,a.epochs+1):
                losses=epoch_fit(model,train,opt,rng,natural,draw,a.steps_per_epoch,a.batch_size,a.device)
                score=feature_fit.geometry_metrics(tuning.meta,*feature_fit.predictions(model,tuning,a.batch_size,a.device))["score"] if tuning is not None else None
                row=dict(epoch=epoch,training_loss=losses,internal_tuning_score=score,source_internal_score=baseline_tuning,
                         elapsed=monotonic()-started)
                print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                print(json.dumps(row),flush=True)
                if best is None or (score is not None and (best["score"] is None or score<best["score"])) or (score is None and best["score"] is None):
                    best=dict(epoch=epoch,score=score)
                    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best_state)
        # Keep the external layout images closed through optimization and checkpoint selection.
        validation=load("external","validation",seeds["validation"])
        original=feature_fit.geometry_metrics(validation.meta,validation.meta["old_xyz"],validation.meta["old_ready_probability"])
        adapted=feature_fit.geometry_metrics(validation.meta,*feature_fit.predictions(model,validation,a.batch_size,a.device))
        empties=dict(training=train.empty,selection=tuning.empty if tuning else [],validation=validation.empty)
    base=align.AlignmentHead()
    base.load_state_dict(source["network"])
    enhanced=dict(source,format=rgb.FORMAT,rgb_schema=rgb.SCHEMA,rgb_network=best_state)
    artifacts=feature_fit.package(root,out,bc,meta,enhanced,base,train_ids,tuning_ids,seeds["validation"],best,manifest_sha)
    # Exercise the same artifact loader as a complete deployable Stack policy.
    packaged,contract=policy.load_actor(out/"bc.pt",task="stack")
    controller=policy.build_policy(root,packaged,contract,device="cpu")
    if not isinstance(controller.observer.rgb_residual,rgb.RGBResidualHead):
        raise RuntimeError("Packaged Stack policy did not load its RGB refinement")
    write_json(out/"fit.json",dict(artifacts,best_epoch=best["epoch"],feedback=meta.get("feedback",{}),
                                  retry_monitor_sha256=meta.get("retry_monitor_sha256")))
    split=dict(fit=train_ids,internal_selection=tuning_ids,independent=seeds["validation"])
    result=dict(selected=best,independent={"original":original,"adapted":adapted},artifacts=artifacts,
                data_protocol_sha256=manifest_sha,conditions=protocol["conditions"],layout_split=split,
                empty_layouts=empties,rgb_schema=rgb.SCHEMA,trainable_parameters=sum(p.numel() for p in model.parameters()),
                elapsed=monotonic()-started,**settings)
    if a.feature_report:
        reference=feature_fit.read(root/a.feature_report)
        if (reference["layout_split"]!=split or reference["artifacts"]["source_bc_sha256"]!=digest(bc)
                or reference["independent"]["original"]!=original):
            raise ValueError("Feature-only comparison does not use the same original BC, scene split and external observations")
        result["feature_only_comparison"]=dict(report_sha256=digest(root/a.feature_report),metrics=reference["independent"]["adapted"])
    write_json(out/"summary.json",result)
    print(json.dumps(dict(selected=best,source_score=original["score"],rgb_score=adapted["score"],**artifacts)),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--feature-report",type=Path,help="Optional completed feature-only fit on the very same roll-ins")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--steps-per-epoch",type=int,default=112)
    p.add_argument("--batch-size",type=int,default=48)
    p.add_argument("--learning-rate",type=float,default=.0004)
    p.add_argument("--seed",type=int,default=43171,help="Match the feature-only internal scene split")
    fit(p.parse_args(argv))


if __name__=="__main__":
    main()
