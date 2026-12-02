"""Single-process EULER GCN+GRU adapter, importing author methods unchanged.

This is window-end reconstruction, NOT pre-event online detection. Local Windows
does not support the author's TensorPipe RPC launcher. No claim of paper parity.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GCNConv
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = ROOT/'third_party/Euler/lanl_experiments'
sys.path.insert(0, str(AUTHOR))
from models.embedders import GCN, DropEdge
from models.recurrent import GRU
from models.euler_detector import DetectorEncoder
from models.euler_interface import Euler_Encoder
from loaders.tdata import TData
from loaders.load_utils import edge_tv_split, std_edge_w


def sparse_eye(n):
    ids = torch.arange(n)
    return torch.sparse_coo_tensor(torch.stack([ids,ids]), torch.ones(n), (n,n)).coalesce()


class SnapshotHead(nn.Module):
    """Same 32->16 output shape as GRU, without cross-window state."""
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(.25)
        self.lin = nn.Linear(32,16)

    def forward(self,x,h0=None,include_h=False):
        out=self.lin(self.drop(x))
        return (out,None) if include_h else out


def make_head(temporal):
    return GRU(32,32,16) if temporal=='gru' else SnapshotHead()


class LocalGCN(GCN):
    """Replace only the RPC-dependent constructor; inherit author forward/decode."""
    def __init__(self, data):
        nn.Module.__init__(self)
        self.data = data
        self.c1 = GCNConv(data.x_dim, 32, add_self_loops=True)
        self.relu = nn.ReLU()
        self.c2 = GCNConv(32, 32, add_self_loops=True)
        self.drop = nn.Dropout(0.25)
        self.tanh = nn.Tanh()
        self.de = DropEdge(0.8)


class LocalEncoder:
    """Call author's loss/sampling/scoring verbatim without a DDP wrapper."""
    decode = Euler_Encoder.decode
    bce = Euler_Encoder.bce
    calc_loss = DetectorEncoder.calc_loss
    score_edges = DetectorEncoder.score_edges

    def __init__(self, module):
        self.module = module


def load_partition(folder, manifest, part, x):
    rows = [r for r in manifest['snapshots'] if r['partition']==part]
    with np.load(folder/'snapshots.npz') as arr:
        eis = [torch.from_numpy(arr[f"ei_{r['index']}"]) for r in rows]
        counts = [torch.from_numpy(arr[f"count_{r['index']}"]) for r in rows]
        # Labels intentionally remain outside TData, including for test/calibration.
        labels = {k:np.concatenate([arr[f"{k}_{r['index']}"] for r in rows])
                  for k in ['exact','hostpair']}
    masks = [edge_tv_split(ei)[0] for ei in eis]
    if not all(len(c)>1 and c.float().std()>0 for c in counts):
        raise ValueError('Author std_edge_w is undefined for a degenerate snapshot')
    data = TData(eis, x, None, masks, ews=std_edge_w(counts))
    return data, rows, labels, counts


def link_metrics(p, n):
    # Match original get_score(p,n): sampled nonedges are anomalous positives.
    y = np.r_[np.zeros(len(p)),np.ones(len(n))]
    score = 1-torch.cat([p,n]).numpy()
    return {'auc':float(roc_auc_score(y,score)), 'ap':float(average_precision_score(y,score))}


def author_cutoff(p,n,fw=.6):
    # Equivalent to utils.get_optimal_cutoff without removed np.long alias.
    y = np.r_[np.ones(len(p)),np.zeros(len(n))]
    fpr,tpr,thresholds = roc_curve(y,torch.cat([p,n]).numpy())
    ix = np.argmin(np.abs((1-fw)*tpr-fw*(1-fpr)))
    return float(thresholds[ix])


def detection_metrics(y, score, cutoff):
    pred = score <= cutoff
    positives = y.astype(bool)
    tp = int((pred & positives).sum())
    fp = int((pred & ~positives).sum())
    return {'edges':len(y),'redteam_edges':int(y.sum()),'tp':tp,'fp':fp,
            'fn':int(y.sum())-tp,'background_edges':int((~positives).sum()),
            'recall':tp/int(y.sum()),'fpr_vs_unlabelled_background':fp/int((~positives).sum()),
            'precision_vs_redteam_labels':tp/max(tp+fp,1),
            'roc_auc':float(roc_auc_score(y,1-score)),
            'average_precision':float(average_precision_score(y,1-score))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('outputs/euler_pilot_data'))
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--patience',type=int,default=5)
    ap.add_argument('--seed',type=int,default=20261111)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--temporal',choices=['gru','none'],default='gru')
    ap.add_argument('--paired-rng',action='store_true',help='Align masks, GCN init, edge dropout and negative sampling across architecture comparisons')
    args = ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    started = time.monotonic()
    manifest = json.loads((args.data/'manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((args.data/'snapshots.npz').read_bytes()).hexdigest()==manifest['npz_sha256']
    x = sparse_eye(manifest['num_hosts']+1)
    train,_,train_labels,_ = load_partition(args.data,manifest,'train',x)
    assert not train_labels['exact'].any()
    gcn = LocalGCN(train)
    rnn = make_head(args.temporal)
    encoder = LocalEncoder(gcn)
    parameters = list(gcn.parameters())+list(rnn.parameters())
    opt = torch.optim.Adam(parameters,lr=.005)
    commit = subprocess.check_output(['git','-C',str(AUTHOR.parent),'rev-parse','HEAD'],text=True).strip()
    protocol = {'author_commit':commit,'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'data_sha256':manifest['npz_sha256'],'mode':'DETECT/window-end reconstruction',
        'architecture':f'GCN {x.size(0)}->32->32; '+('GRU 32->32->16' if args.temporal=='gru' else 'snapshot dropout + linear 32->16, no recurrence'),
        'train_mask_sha256':hashlib.sha256(b''.join(m.numpy().tobytes() for m in train.masks)).hexdigest(),
        'initial_gcn_sha256':hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in gcn.parameters())).hexdigest(),
        'parameters':sum(p.numel() for p in parameters),'train_negative_ratio':10,'validation_negative_ratio':1,
        'lr':.005,'fp_weight':.6,'drop_edge_probability':.8,'dropout':.25,
        'early_stopping':'heldout-edge + synthetic-nonedge ROC-AUC + AP; no redteam labels',
        'threshold':'author balanced link/nonedge ROC rule on separate calibration period',
        'edge_weights':'author std_edge_w (integer-scaled sigmoid, not z-score)',
        'changes':['single-process execution in place of RPC/DDP',
                   'sparse one-hot identity, numerically checked against dense identity',
                   'see data manifest for loader corrections and pilot vocabulary scope',
                   'current PyTorch/PyG dependencies; no bitwise equivalence claim'],
        'label_caveat':'unlabelled background is not independently verified benign',
        'device':'cpu','torch':torch.__version__}
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(json.dumps({'phase':'training','nodes':x.size(0),'snapshots':train.T,
                      'parameters':protocol['parameters']}),flush=True)
    best_metric, best_state, best_epoch, stale = -1.,None,None,0
    for epoch in range(1,args.epochs+1):
        tic = time.monotonic()
        if args.paired_rng:
            torch.manual_seed(args.seed+epoch*10007)
            np.random.seed(args.seed+epoch*10007)
        gcn.train(); rnn.train(); opt.zero_grad(set_to_none=True)
        zs = rnn(gcn.inner_forward(TData.TRAIN),None)
        loss = encoder.calc_loss(zs,TData.TRAIN,10)
        assert torch.isfinite(loss).all()
        loss.backward(); opt.step()
        loss_value = float(loss.detach())
        del zs,loss
        gcn.eval(); rnn.eval()
        with torch.no_grad():
            if args.paired_rng:
                np.random.seed(args.seed+epoch*10007+1)
            zs = rnn(gcn.inner_forward(TData.TRAIN),None)
            p,n = encoder.score_edges(zs,TData.VAL,1)
            val = link_metrics(p,n)
        metric = val['auc']+val['ap']
        improved = metric>best_metric
        if improved:
            best_metric=metric;best_epoch=epoch;stale=0
            best_state = {'gcn':deepcopy(gcn.state_dict()),'rnn':deepcopy(rnn.state_dict())}
        elif epoch>=2:
            stale+=1
        row = {'epoch':epoch,'loss':loss_value,'synthetic_link_validation':val,
               'best_epoch':best_epoch,'seconds':time.monotonic()-tic}
        with (args.output/'training.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        if stale>=args.patience:
            break
    gcn.load_state_dict(best_state['gcn']);rnn.load_state_dict(best_state['rnn'])
    gcn.eval();rnn.eval()
    with torch.no_grad():
        _,h = rnn(gcn.inner_forward(TData.ALL),None,include_h=True)
        if args.paired_rng:
            torch.manual_seed(args.seed+2000001)
            np.random.seed(args.seed+2000001)
        cal,_,cal_labels,_ = load_partition(args.data,manifest,'calibration',x)
        assert not cal_labels['exact'].any()
        gcn.data=cal
        z,h = rnn(gcn.inner_forward(TData.ALL),h,include_h=True)
        p,n = encoder.score_edges(z,TData.ALL,1)
        cutoff = author_cutoff(p,n)
        np.savez_compressed(args.output/'calibration_scores.npz',observed=p.numpy(),nonedges=n.numpy())
        # A supplementary fixed alert-budget threshold uses observed calibration edges only.
        budgets = {str(q):float(np.quantile(p.numpy(),q,method='lower')) for q in [.001,.0001]}
        torch.save({**best_state,'calibration_hidden':h,'cutoff':cutoff,'best_epoch':best_epoch,
                    'seed':args.seed,'temporal':args.temporal},args.output/'model.pt')
        test,rows,labels,counts = load_partition(args.data,manifest,'test',x)
        gcn.data=test
        z,_ = rnn(gcn.inner_forward(TData.ALL),h,include_h=True)
        scores = torch.cat([encoder.decode(test.eis[i],z[i]) for i in range(test.T)]).numpy()
    src = torch.cat([ei[0] for ei in test.eis]).numpy()
    dst = torch.cat([ei[1] for ei in test.eis]).numpy()
    starts = np.concatenate([np.full(r['edges'],r['start'],dtype=np.int64) for r in rows])
    ends = np.concatenate([np.full(r['edges'],r['end'],dtype=np.int64) for r in rows])
    table = pa.table({'window_start':starts,'window_end':ends,'src_id':src,'dst_id':dst,
                      'count':torch.cat(counts).numpy(),'link_score':scores,
                      'redteam_exact':labels['exact'],'redteam_hostpair':labels['hostpair']})
    pq.write_table(table,args.output/'test_scores.parquet',compression='zstd')
    result = {'status':'completed','best_epoch':best_epoch,'epochs_run':epoch,
              'stopping_reason':'patience' if stale>=args.patience else 'epoch_limit',
              'seconds':time.monotonic()-started,'author_cutoff':cutoff,
              'exact_labels':detection_metrics(labels['exact'],scores,cutoff),
              'hostpair_labels':detection_metrics(labels['hostpair'],scores,cutoff),
              'supplementary_calibration_alert_budgets':{q:{'link_cutoff':c,**detection_metrics(labels['exact'],scores,c)} for q,c in budgets.items()}}
    assert np.isfinite(scores).all()
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
