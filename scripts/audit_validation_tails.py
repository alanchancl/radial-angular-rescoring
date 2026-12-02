"""Read-only validation replay of 60 committed checkpoints. No optimizer/backward."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from argus_local_components import load_data,TData
from causal_intervention_components import InterventionModel
from run_initialization_factorial import digest,SEED
from run_euler_local import link_metrics
from factorial_diagnostics import write_csv

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/s1_tail_audit'
ORIGINAL=ROOT/'outputs/initialization_factorial'
INTERVENTION=ROOT/'outputs/causal_interventions'
CELLS=['baseline_AA','baseline_BB','active_AA','active_BB','reverse_AA','reverse_BB']


def location(cell):
    return (ORIGINAL,cell.split('_')[1]) if cell.startswith('baseline') else (INTERVENTION,cell)


def tails(p):
    a=p.detach().numpy().astype(np.float64)
    return dict(observed_count=len(a),p001=float(np.quantile(a,.001)),p01=float(np.quantile(a,.01)),
                p05=float(np.quantile(a,.05)),p50=float(np.median(a)),p_mean=float(a.mean()),
                negative_logit_fraction=float((a<.5).mean()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cells',nargs='+',default=CELLS);args=ap.parse_args()
    assert set(args.cells)<=set(CELLS);torch.set_num_threads(2)
    dest=OUT/'validation';dest.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'outputs/boundary_405h/data/all_3600';manifest=json.loads((folder/'manifest.json').read_text())
    data,snapshots,_,_=load_data(folder,manifest,'train',SEED)
    negs={};hashes={}
    for epoch in range(1,11):
        np.random.seed(SEED+epoch*10007+1);negs[epoch]=data.get_negative_edges(TData.VAL,1);hashes[epoch]=digest(negs[epoch])
    for cell in args.cells:
        root,key=location(cell);records=[json.loads(x) for x in (root/'runs'/key/'training.jsonl').read_text().splitlines()]
        model=InterventionModel(data,reverse=cell.startswith('reverse'));model.eval()
        for epoch in range(1,11):
            name=f'{cell}_{epoch:02d}';done=dest/(name+'.json')
            if done.exists():continue
            tic=time.monotonic();checkpoint=torch.load(root/'runs'/key/f'epoch_{epoch:02d}.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(checkpoint['model']);assert hashes[epoch]==records[epoch-1]['validation_negative_sha256']
            windows=[];ps=[];ns=[]
            with torch.no_grad():
                z,_=model(TData.TRAIN)
                for i,r in enumerate(snapshots):
                    p=model.decode(data.ei_masked(TData.VAL,i),z[i]);n=model.decode(negs[epoch][i],z[i])
                    windows.append(dict(cell=cell,epoch=epoch,start=r['start'],**tails(p)))
                    ps.append(p);ns.append(n)
                p=torch.cat(ps);n=torch.cat(ns);metrics=link_metrics(p,n)
                for k in ['auc','ap']:assert abs(metrics[k]-records[epoch-1]['link_validation'][k])<2e-6,(cell,epoch,k,metrics,records[epoch-1])
                val_loss=float(((-torch.log(p+1e-6).mean()-torch.log(1-n+1e-6).mean())*.5))
                assert abs(val_loss-records[epoch-1]['validation_loss'])<2e-6
            result=dict(cell=cell,epoch=epoch,**tails(p),validation_auc=metrics['auc'],validation_ap=metrics['ap'],validation_loss=val_loss,
                negative_p99=float(np.quantile(n.numpy().astype(np.float64),.99)),
                window_p01_median=float(np.median([w['p01'] for w in windows])),
                max_validation_metric_error=max(abs(metrics[k]-records[epoch-1]['link_validation'][k]) for k in ['auc','ap']),
                validation_negative_sha256=hashes[epoch],seconds=time.monotonic()-tic)
            test=json.loads((root/'trajectory'/f'{key}_{epoch:02d}.json').read_text())
            result.update(detected50=test['detected50'],recall50=test['recall50'],observed_p01_minus_negative_p99=result['p01']-result['negative_p99'])
            write_csv(dest/(name+'_windows.csv'),windows);done.write_text(json.dumps(result,indent=2))
            print(json.dumps({k:result[k] for k in ['cell','epoch','p01','negative_logit_fraction','detected50','seconds']}),flush=True)
    if all((dest/f'{c}_{e:02d}.json').exists() for c in CELLS for e in range(1,11)):
        (OUT/'validation_complete.json').write_text(json.dumps(dict(complete=True,checkpoints=60)))


if __name__=='__main__':main()
