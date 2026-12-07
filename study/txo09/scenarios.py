"""Conditional liquidation-price scenarios for three eligible TXO hedge contracts."""
import numpy as np
from .surface import NODES,WEIGHTS,finite

def scenarios(d,stress=.6,persist=.25,drift=0.,vol_resid=.15):
    n=len(d['date']);risk=d['risk'];f=d['fwd'];pf=10000/f
    w=np.broadcast_to(WEIGHTS,(n,len(NODES))).copy()
    # Shrink 20/63-session futures carry toward zero; reweight joint scenarios.
    if drift:
        m=d['mkt']
        mu=np.clip((.3*m[:,7]+.7*m[:,8])*10000*d['horizon']/risk,-.32,.32)*drift
        w*=np.exp(mu[:,None]*NODES)
        w/=w.sum(axis=1,keepdims=True)
    m=d['mark'];pred=d['pred'].astype(float)
    amount=np.maximum(.025*pf[:,None,None],pred)
    off=d['offs'];cur=d['curve']
    peermean=np.stack((cur[:,:,:,0],cur[:,:,:,2]),axis=-1).astype(float)
    peerdev=np.stack((cur[:,:,:,1],cur[:,:,:,3]),axis=-1).astype(float)
    # A liquid series can deteriorate when the contract moves into the money.
    # Some own opening dislocation persists; local dispersion allows for a further adverse quote.
    level=(1-persist)*(peermean+stress*peerdev)+persist*off[:,:,None,:]
    bid=np.maximum(.025*pf[:,None,None],amount-level[:,:,:,0])
    ask=np.maximum(.025*pf[:,None,None],amount+level[:,:,:,1])
    a0=d['ask'][:,0];hb=d['bid'][:,1:]
    t=bid[:,0]*(1.-.001)-a0[:,None]*(1.+.001)-.8*pf[:,None]
    v=hb[:,:,None]*(1.-.001)-ask[:,1:]*(1.+.001)-.8*pf[:,None,None]
    sign=d['sign'];fb=d['tx_bid'];fa=d['tx_ask']
    mid=np.where(np.isfinite(fa+fb)&(fb>0)&(fa>=fb),.5*(fa+fb),d['tx0'])
    width=np.where(np.isfinite(fa+fb)&(fb>0)&(fa>=fb),fa-fb,2.)
    entry=np.where(sign>0,fb[:,None],fa[:,None]);entry=np.where(np.isfinite(entry)&(entry>0),entry,mid[:,None])
    close=mid[:,None,None]*np.exp(risk[:,None,None]*1e-4*NODES[None,None,:])+sign[:,:,None]*.5*width[:,None,None]
    u=(entry[:,:,None]-close-sign[:,:,None]*(.3+.00002*(entry[:,:,None]+close)))*pf[:,None,None]
    u=np.where(sign[:,:,None]==0,0.,u)
    stat=lambda x: np.einsum('ijk,ik->ij',x,w)
    ts=t[:,None,:]
    # Volatility residual shared by both options and additional quote dispersion common to the series.
    vega=np.exp(-.5*d['z']**2)/np.sqrt(2*np.pi)*np.sqrt(d['days']/365.)[:,None]*10000*d['iv']*vol_resid*np.sqrt(d['horizon'])[:,None]
    # T's own second moment is independent of which hedge is routed.
    tt=stat(ts*ts)+vega[:,:1]**2
    uu=stat(u*u);vv=stat(v*v)+vega[:,1:]**2
    tu=stat(ts*u);tv=stat(ts*v)-vega[:,:1]*vega[:,1:];uv=stat(u*v)
    vv+=stress**2*stat(peerdev[:,1:,:,1]**2)
    tv+=.25*stress**2*stat(peerdev[:,:1,:,0]*peerdev[:,1:,:,1])
    tt+=stress**2*stat(peerdev[:,:1,:,0]**2)
    return dict(tt=tt,uu=uu,vv=vv,tu=tu,tv=tv,uv=uv,mt=stat(ts),mu=stat(u),mv=stat(v))

def choose_hq(d,s,anchor_h,anchor_q,shrink=.03,canonical=False):
    sg=d['sign'];ds=d['ds'][:,:1];dh=d['ds'][:,1:]
    p=shrink*d['risk'][:,None]**2
    origin_h=anchor_h;origin_q=anchor_q
    uu=np.maximum(s['uu']+p,1.e-9);vv=np.maximum(s['vv']+.3*p,1.e-9);uv=s['uv']
    tu=s['tu']-p*origin_h;tv=s['tv']-.3*p*origin_q
    def limit(h):return sg*np.clip(sg*h,0,3)
    best=np.full(sg.shape,np.inf);bx=np.zeros_like(sg,dtype=float);bq=bx.copy()
    def consider(h,q):
        diff=(uu*h*h+vv*q*q+2*(tu*h+tv*q+uv*h*q)) + p*(origin_h**2+.3*origin_q**2)
        ok=diff<best
        np.copyto(best,diff,where=ok);np.copyto(bx,h,where=ok);np.copyto(bq,q,where=ok)
    if not canonical:
        q=np.clip((uv*tu-uu*tv)/np.maximum(uu*vv-uv**2,1e-8),0.,2.)
        for k in (q,np.zeros_like(q),np.full_like(q,2.)):
            consider(limit(-(tu+uv*k)/uu),k)
        for h in (np.zeros_like(q),3*sg):
            consider(h,np.clip(-(tv+uv*h)/vv,0,2))
    else:
        qmid=(dh*tu-tv-ds*(uv-dh*uu))/np.maximum(1e-8,vv+dh*dh*uu-2*dh*uv)
        qs=[qmid,np.zeros_like(dh),np.full_like(dh,2.)]
        for h in (np.zeros_like(dh),3*sg):
            qs.extend((np.divide(ds-h,dh,out=np.zeros_like(dh),where=np.abs(dh)>1.e-8),-(tv+uv*h)/vv))
        for qq in qs:
            q=np.clip(qq,0,2);consider(limit(ds-dh*q),q)
    return bx,bq,best

def priors(d):
    bid=d['bid'][:,1:];ask=d['ask'][:,1:];f=d['fwd'][:,None]
    fee=.8*1e4/f+.001*(bid+ask)
    qr=d['ratio']/(1+2*(ask-bid+fee)/np.maximum(1e4/f,.5*(ask+bid)))
    hh=d['sign']*np.clip(d['sign']*(d['ds'][:,:1]-qr*d['ds'][:,1:]),0,3)
    # Only the spread leg uses the portfolio actually locked in release 0.7.
    hr=hh.copy();qr=qr.copy();hr[:,2]=d['baseh'];qr[:,2]=d['baseq']
    return hr,qr
