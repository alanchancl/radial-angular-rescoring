"""Replay selected Argus weights on period two, in chronological shard order."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from argus_local_components import LocalModel, TData, load_data
from evaluate_diagnostic_budgets import hash_keys
from geometry_followup_cache import vectors
from run_frozen_blind import ROOT, datadir, read_plan

OUT = ROOT / "outputs/lanl_mechanism_eight_seeds"
OLD = ROOT / "outputs/geometry_followup_v1"
DEV8 = ROOT / "outputs/fixed_gamma1_eight_seeds_v1"
METHODS = {"ip": None, "radial": 0, "g0.25": .25, "g0.5": .5, "g1": 1, "g2": 2, "g4": 4, "g8": 8}


def replay(protocol, seeds):
    torch.set_num_threads(1)
    plan = read_plan()
    folder = datadir("temporal", plan)
    manifest = json.loads((folder / "manifest.json").read_text())
    transfer = protocol == "temporal_transfer"
    hosts = json.loads((folder / "hosts.json").read_text())
    original = json.loads((datadir("development", plan) / "hosts.json").read_text()) if transfer else hosts
    if transfer:
        lookup = {name: i for i, name in enumerate(original)}
        pairs = [(j, lookup[name]) for j, name in enumerate(hosts) if name in lookup]
        indices = torch.tensor(pairs).T.contiguous()
        mapped = torch.sparse_coo_tensor(indices, torch.ones(len(pairs)), (len(hosts)+1, len(original)+1)).coalesce()
    runs = {}
    for seed in seeds:
        base = (ROOT / "outputs/frozen_blind_v1") if seed <= 105 else (DEV8 if transfer else OUT)
        run = base / ("development" if transfer else "temporal") / "runs" / f"baseline_{seed}"
        epoch = json.loads((run/"selection.json").read_text())["selected_epoch"]
        checkpoint = run / f"epoch_{epoch:02d}.pt"
        sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        dest = OUT/"windows"/protocol/f"argus_ip_{seed}"
        if (dest/"complete.json").exists() and (dest/"windows.csv").exists():
            saved = json.loads((dest/"complete.json").read_text())
            if (saved.get("checkpoint_sha256")==sha and saved.get("seed")==seed and
                    saved.get("protocol")==protocol and saved.get("epoch")==epoch and
                    saved.get("windows_sha256")==hashlib.sha256((dest/"windows.csv").read_bytes()).hexdigest()):
                continue
        hidden = None
        if transfer:
            cache = (OLD if seed <= 105 else DEV8) / "cache/development" / f"argus_ip_{seed}"
            last = torch.load(cache/"terminal_state.pt",weights_only=True,map_location="cpu")
            assert last["checkpoint_sha256"] == sha
            hidden = torch.zeros(last["h"].shape[0],len(hosts)+1,last["h"].shape[2])
            hidden[:,indices[0]] = last["h"][:,indices[1]]
        runs[seed] = dict(checkpoint=checkpoint,sha=sha,epoch=epoch,h=hidden,results=[])
    if not runs:
        return
    with torch.inference_mode():
        for hour,row in enumerate(manifest["snapshots"]):
            data,_,_,labels = load_data(folder,manifest,row["partition"],20261111,rows_override=[row])
            if transfer:
                data.xs=mapped
                data.x_dim=len(original)+1
            src,dst = data.eis[0].numpy()
            y=labels[0].numpy()
            tie=hash_keys(row["start"],src,dst) if row["partition"]=="test" and y.any() else None
            for seed,r in runs.items():
                if hour==0:
                    model=LocalModel(data)
                    model.load_state_dict(torch.load(r["checkpoint"],weights_only=True,map_location="cpu")["model"])
                    model.eval()
                    r["model"]=model
                model=r["model"]
                model.set_data(data)
                emb=model.gcn.forward_once(TData.ALL,0)
                z,r["h"]=model.head(emb.unsqueeze(0),r["h"],include_h=True)
                if row["partition"]!="test":
                    continue
                if tie is not None:
                    _,dot,P,c=vectors(z[0],src,dst)
                for name,gamma in METHODS.items():
                    hits=0
                    if tie is not None:
                        score=dot if gamma is None else P if gamma==0 else P*((1+c)/2)**gamma
                        ids=np.lexsort((dst,src,tie,score))[:50]
                        hits=int(y[ids].sum())
                    r["results"].append(dict(hour=row["start"],method=name,candidates=len(y),red_pairs=int((y>0).sum()),
                                            red_events=int(y.sum()),alerts=min(50,len(y)),detected_events=hits))
            if hour%60==0:
                print(protocol,seeds,hour,flush=True)
    for seed,r in runs.items():
        dest=OUT/"windows"/protocol/f"argus_ip_{seed}"
        dest.mkdir(parents=True,exist_ok=True)
        results=r["results"]
        assert len(results)==199*8 and all(t["alerts"]==50 for t in results)
        assert sum(t["red_events"] for t in results if t["method"]=="ip")==333
        if seed<=105:
            with (OLD/"analysis"/protocol/f"argus_ip_{seed}"/"windows.csv").open() as f:
                previous={(int(t["hour"]),t["method"]):t for t in csv.DictReader(f)}
            for t in results:
                ref=previous[t["hour"],t["method"]]
                assert all(int(ref[k])==t[k] for k in t if k!="method"),(seed,t,ref)
        with (dest/"windows.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
        (dest/"complete.json").write_text(json.dumps(dict(seed=seed,epoch=r["epoch"],checkpoint=str(r["checkpoint"]),
            checkpoint_sha256=r["sha"],windows_sha256=hashlib.sha256((dest/"windows.csv").read_bytes()).hexdigest(),protocol=protocol,historical_hourly_parity=seed<=105),indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("protocol",choices=["temporal","temporal_transfer"])
    parser.add_argument("seeds",type=int,nargs="+")
    args=parser.parse_args()
    replay(args.protocol,args.seeds)
