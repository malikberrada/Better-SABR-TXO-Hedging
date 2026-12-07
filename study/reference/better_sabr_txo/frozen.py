"""Portable forest weights and entry-only hedge positions (normalized TX and TXO)."""
from pathlib import Path
import numpy as np
from .policy import prepare_open,physics,solve

def save_forest(path, model):
    tree,scale=model
    data={}
    for i,t in enumerate(tree.estimators_):
        v=t.tree_
        for k,x in [('left',v.children_left),('right',v.children_right),('feat',v.feature),
                    ('cut',v.threshold),('value',v.value[:,:,0]*scale)]:
            data[f'{i}_{k}']=x
    data['trees']=np.asarray(len(tree.estimators_))
    np.savez_compressed(path,**data)

def read_weights(path):
    with np.load(path,allow_pickle=False) as f:return dict(f)

def predict_tree(weights,X):
    X=np.asarray(X,dtype=np.float32)
    total=np.zeros((len(X),9))
    rows=np.arange(len(X))
    for i in range(int(weights['trees'])):
        key=f'{i}_'
        left,right,feat,cut,val=[weights[key+k] for k in ('left','right','feat','cut','value')]
        node=np.zeros(len(X),dtype=int)
        for _ in range(1+len(cut)):
            use=left[node]>=0
            if not use.any():break
            n=node[use];go_left=X[rows[use],feat[n]]<=cut[n]
            node[use]=np.where(go_left,left[n],right[n])
        total+=val[node]
    return total/int(weights['trees'])

def positions(opening,hedge_history,horizon,weights):
    """Opening arrays from exec_data.opening plus book_stats and other_book_stats;
    hedge_history is the five opening-available descriptors of each nonreserved hedge.
    Return signed TX contracts and short TXO contracts per long target option.
    """
    if horizon not in (1,2):raise ValueError('Horizon must be one or two sessions')
    j=2
    o=prepare_open(opening,j,horizon)
    X=np.column_stack((o['X'],hedge_history[:,j],np.full(len(o['ds']),horizon)))
    raw=.25*predict_tree(weights,X)+.75*physics(o)
    out={}
    for label,canonical in (('model',False),('bartlett',True)):
        h,q,_=solve(o,raw,canonical,.03)
        out[label]={'tx_to_sell':h/4.,'options_to_sell':q}
    out.update(hedge_strike=opening['h_strike'][:,j],hedge_side=opening['h_side'][:,j],series=opening['series'])
    return out
