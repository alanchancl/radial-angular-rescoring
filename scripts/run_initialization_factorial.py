"""Four module-initialization cells, ten fixed epochs; no test access during training."""
import json,hashlib,time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from argus_local_components import LocalModel,SOAP,TData,load_data,reference_initialization_rng,parameter_hash
from run_euler_local import link_metrics

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/boundary_405h';OUT=ROOT/'outputs/initialization_factorial'
SEED=20261111
OLD={'AA':BASE/'runs/boundary/argus_bce_20261111','BB':BASE/'runs/init_only/argus_bce_20261112'}

def digest(edges):
    return hashlib.sha256(b''.join(e.numpy().tobytes() for e in edges)).hexdigest()

def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    data=BASE/'data/all_3600';manifest=json.loads((data/'manifest.json').read_text())
    reference=json.loads((ROOT/'outputs/diagnostic_v2/data/all_3600/manifest.json').read_text())
    d=hashlib.sha256()
    for r in manifest['snapshots']:d.update((data/r['file']).read_bytes())
    assert d.hexdigest()==manifest['npz_sha256']
    train,_,_,_=load_data(data,manifest,'train',SEED)
    mask_hash=digest(train.masks);initial={};hashes={}
    for label,seed in [('A',SEED),('B',SEED+1)]:
        reference_initialization_rng(reference,seed);model=LocalModel(train,encoder='argus',temporal='gru',flows=True)
        old=json.loads((OLD[label*2]/'protocol.json').read_text())
        hashes[label]={'gcn':parameter_hash(model.gcn),'head':parameter_hash(model.head)}
        assert hashes[label]['gcn']==old['initial_gcn_sha256'] and hashes[label]['head']==old['initial_head_sha256']
        assert mask_hash==old['mask_sha256'];initial[label]=deepcopy(model.state_dict())
    protocol=dict(scope='Developmental module-initialization factorial; post-hoc test diagnostics, no test selection',
        cells=['AA','BB','AB','BA'],epochs=10,seed=SEED,mask_seed=SEED,negative_seed=SEED,validation_negative_seed=SEED,
        data_sha256=d.hexdigest(),mask_sha256=mask_hash,initial_hashes=hashes,
        head_scope='GRU plus output linear projection',encoder='Argus LANL GCN/NNConv',loss='BCE',optimizer='SOAP Adam, lr=.01',
        dropout='Feature/head dropout preserved with fixed torch RNG; Argus LANL forward does not call DropEdge',
        selection='Report old patience-3 policy and best proxy AUC+AP within fixed ten epochs; neither uses test labels',
        limitation='Two selected seed levels only; interaction possible; not population-level variance attribution')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    checks=[]
    for cell in protocol['cells']:
        folder=OUT/'runs'/cell;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            checks.append(json.loads((folder/'complete.json').read_text()));continue
        model=LocalModel(train,encoder='argus',temporal='gru',flows=True)
        mixed={k:v for k,v in initial[cell[0]].items() if k.startswith('gcn.')}
        mixed.update({k:v for k,v in initial[cell[1]].items() if k.startswith('head.')});model.load_state_dict(mixed)
        assert parameter_hash(model.gcn)==hashes[cell[0]]['gcn'] and parameter_hash(model.head)==hashes[cell[1]]['head']
        opt=SOAP(model.parameters(),lr=.01,mode='adam',weight_decay=0.)
        existing=sorted(folder.glob('epoch_*.pt'));start=1
        if existing:
            saved=torch.load(existing[-1],weights_only=True,map_location='cpu');model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);start=saved['epoch']+1
        records=[]
        if (folder/'training.jsonl').exists():records=[json.loads(x) for x in (folder/'training.jsonl').read_text().splitlines() if json.loads(x)['epoch']<start]
        for epoch in range(start,11):
            tic=time.monotonic();model.set_data(train);torch.manual_seed(SEED+epoch*10007);np.random.seed(SEED+epoch*10007)
            model.train();opt.zero_grad(set_to_none=True);z,_=model(TData.TRAIN,checkpoint_graph=True)
            np.random.seed(SEED+epoch*10007);ns=train.get_negative_edges(TData.TRAIN,1);neg_hash=digest(ns)
            loss=torch.zeros((),dtype=torch.float32)
            for i in range(train.T):
                p=model.decode(train.ei_masked(TData.TRAIN,i),z[i]);n=model.decode(ns[i],z[i])
                loss=loss+(-torch.log(p+1e-6).mean()-torch.log(1-n+1e-6).mean())*.5/train.T
            assert torch.isfinite(loss);loss.backward()
            grad=float(torch.sqrt(sum(p.grad.detach().double().square().sum() for p in model.parameters() if p.grad is not None)))
            assert np.isfinite(grad);opt.step();value=float(loss.detach());del z,loss,ns
            model.eval()
            with torch.no_grad():
                z,_=model(TData.TRAIN);np.random.seed(SEED+epoch*10007+1);ns=train.get_negative_edges(TData.VAL,1);val_hash=digest(ns)
                ps=torch.cat([model.decode(train.ei_masked(TData.VAL,i),z[i]) for i in range(train.T)])
                neg=torch.cat([model.decode(ns[i],z[i]) for i in range(train.T)])
                val=link_metrics(ps,neg);vloss=float(((-torch.log(ps+1e-6).mean()-torch.log(1-neg+1e-6).mean())*.5))
            del z,ns,ps,neg
            row=dict(cell=cell,epoch=epoch,loss=value,gradient_l2=grad,validation_loss=vloss,link_validation=val,
                training_negative_sha256=neg_hash,validation_negative_sha256=val_hash,seconds=time.monotonic()-tic)
            # Store each epoch independently; optimizer supports resuming without new random streams.
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,cell=cell),folder/f'epoch_{epoch:02d}.pt')
            records.append(row);(folder/'training.jsonl').write_text('\n'.join(json.dumps(x) for x in records)+'\n')
            print(json.dumps(row),flush=True)
        check={'cell':cell,'epochs':10,'anchor_training_metrics_reproduced':None,'exact_parameter_match':None}
        if cell in OLD:
            oldrows=[json.loads(x) for x in (OLD[cell]/'training.jsonl').read_text().splitlines()]
            for a,b in zip(records,oldrows):
                assert abs(a['loss']-b['loss'])<1e-6
                for k in ['auc','ap']:assert abs(a['link_validation'][k]-b['link_validation'][k])<1e-6
            old=torch.load(OLD[cell]/'model.pt',weights_only=True,map_location='cpu')
            now=torch.load(folder/f"epoch_{old['best_epoch']:02d}.pt",weights_only=True,map_location='cpu')
            differences={k:float((now['model'][k]-v).abs().max()) for k,v in old['model'].items()}
            err=max(differences.values())
            check.update(exact_parameter_match=err==0,anchor_training_metrics_reproduced=True,anchor_epoch=old['best_epoch'],
                max_parameter_difference=err,parameter_differences=differences,
                note='Initial parameter hashes and training metrics match; final weights not required bitwise equal. Functional replay checked separately; do not equate metric agreement to identical parameters.')
        (folder/'complete.json').write_text(json.dumps(check,indent=2));checks.append(check)
    allrows=[[json.loads(x) for x in (OUT/'runs'/c/'training.jsonl').read_text().splitlines()] for c in protocol['cells']]
    for e in range(10):
        for key in ['training_negative_sha256','validation_negative_sha256']:
            assert len({r[e][key] for r in allrows})==1
    (OUT/'training_complete.json').write_text(json.dumps({'complete':True,'checks':checks,'sampling_hashes_equal':True},indent=2))

if __name__=='__main__':main()
