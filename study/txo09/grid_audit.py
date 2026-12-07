"""Paired circular bootstrap with benchmark reselection on every draw."""
import numpy as np

def bootstrap(grid,bench,block=5,reps=10000):
    daily=np.column_stack((grid,bench));n,g=grid.shape
    cum=np.vstack((np.zeros(daily.shape[1]),np.cumsum(np.vstack((daily,daily[:block])),axis=0)))
    sums=cum[block:block+n]-cum[:n];r=n%block
    if r:partial=cum[r:r+n]-cum[:n]
    rng=np.random.default_rng(73091);boot=np.empty((reps,g));blocks=(n+block-1)//block
    for i in range(0,reps,100):
        b=min(100,reps-i);ix=rng.integers(n,size=(b,blocks))
        cnt=np.zeros((b,n));np.add.at(cnt,(np.arange(b)[:,None],ix[:,:-1] if r else ix),1.)
        totals=cnt@sums
        if r:totals+=partial[ix[:,-1]]
        boot[i:i+b]=100*(1-np.sqrt(totals[:,:g]/totals[:,g:].min(axis=1,keepdims=True)))
    gain=100*(1-np.sqrt(grid.sum(axis=0)/bench.sum(axis=0).min()))
    low,high=np.quantile(boot,[.025,.975],axis=0)
    standard=boot.std(axis=0,ddof=1);valid=standard>1e-12
    maxerr=((boot[:,valid]-gain[valid])/standard[valid]).max(axis=1)
    critical=np.quantile(maxerr,.975)
    sim=gain-critical*standard
    return gain,low,high,sim,float(critical)
