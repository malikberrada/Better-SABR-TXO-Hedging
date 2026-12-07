"""Conditional second moments of executable option and future cash flows."""
from itertools import product
import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import ExtraTreesRegressor
from sabrcurve.quoted import option_fee
from sabrcurve.quoted_futures import tx_cashflow
from .data import orientation

# Feature construction reads only the opening state.
def prepare_open(d,j,horizon):
    forward, ds, dh = d['forward'], d['delta'], d['h_delta'][:,j]
    sign, qr = orientation(d,j)
    unit = 1.e4 / forward
    risk = np.maximum(18., d['atm']*10000*np.sqrt(horizon/252.))
    scale = risk/unit
    a,b = d['ask'],d['bid']
    valid_bid = (b>0)&(b<=a)&np.isfinite(b)
    b = np.where(valid_bid,b,0.)
    hb,ha = d['h_bid'][:,j],d['h_ask'][:,j]
    m,hm = d['mark'],d['h_mark'][:,j]
    side,hs = d['side'],d['h_side'][:,j]
    fb,fa = d['tx_bid0'],d['tx_ask0']
    # A missing unused side can never change the price of a traded side.
    mid = np.where(np.isfinite(fb+fa)&(fb>0)&(fa>=fb), (fb+fa)/2, d['tx0'])
    width = np.where(np.isfinite(fb+fa)&(fb>0)&(fa>=fb), fa-fb, 2.0)
    u0 = np.where(sign==0,0., -sign*(width+.30+.00004*mid))*unit/risk
    # Stable entry-known benchmark for liquidation. Forest predicts the residual.
    bt = np.maximum(0.,m-.35*np.minimum(np.maximum(0.,m-b),2*scale))
    ah = hm+.35*np.minimum(np.maximum(0.,ha-hm),2*scale)
    t0 = (bt-a-option_fee(a,bt))*unit/risk
    v0 = (hb-ah-option_fee(hb,ah))*unit/risk
    z,hz=d['z'],d['h_z'][:,j]
    def logp(x):
        return np.log1p(np.maximum(0,x))
    def rel(x,center):
        return (x-center)/np.maximum(1.,center)
    def finite(x):
        return np.nan_to_num(x,nan=0,posinf=15,neginf=-15).clip(-15,15)
    sig=d['atm']
    vol_ratio = logp(d['volume'])-logp(d['h_volume'][:,j])
    term=np.log1p(d['days'])/3
    smile = np.array([ds,dh,z,hz,ds-dh,np.abs(z-hz),qr,d['rho'],logp(d['nu']),d['iv']/sig,d['h_iv'][:,j]/sig]).T
    fdata = [(mid-d['tx0'])/scale, (forward-d['tx0'])/scale, width/scale,
             (d['tx_last']-d['tx_open'])/scale,(d['tx_high']-d['tx_low'])/scale,
             (d['next_tx']-d['tx0'])/scale, (mid-d['tx_last'])/scale]
    liq = [(a-m)/scale,(ha-hm)/scale,(m-b)/scale,(hm-hb)/scale,
           rel(a,m),rel(ha,hm),rel(b,m),rel(hb,hm),logp((a-b)*unit), logp((ha-hb)*unit),
           logp(d['h_volume'][:,j]),logp(d['h_oi'][:,j]),logp(d['volume']),vol_ratio,
           (d['last']-m)/scale,(d['h_last'][:,j]-hm)/scale,
           (ha-hb)/np.maximum(1,ha+hb), (a-b)/np.maximum(1,a+b),
           (d['neighbor_bid']-b)/scale,(d['h_neighbor_ask'][:,j]-ha)/scale]
    distance=(d['strike']-d['h_strike'][:,j])/scale
    X=np.column_stack((side,hs,side==hs,sign,term,dist_abs(distance),distance, sig,smile,
                       *liq,*fdata, np.log1p(d['book_stats'][:,:2]),d['book_stats'][:,2:],
                       np.log1p(d['other_book_stats'][:,:2]),valid_bid,
                       d['bid_delta']-ds,d['h_ask_delta'][:,j]-dh))
    return dict(X=finite(X).astype(np.float32),ds=ds,dh=dh,qratio=qr,sign=sign,
                offset=np.column_stack((t0,u0,v0)),risk=risk,
                z=z,hz=hz,side=side,hs=hs,atm=sig,iv=d['iv'],hiv=d['h_iv'][:,j],
                fk=d['strike']/forward,hfk=d['h_strike'][:,j]/forward,days=d['days'],
                distance=distance,mark=m*unit/risk,hmark=hm*unit/risk,
                width=(ha-hb)*unit/risk, horizon=horizon)


def dist_abs(x):
    return np.abs(x)


def coordinates(o,cash):
    cash = cash/o['risk'][:,None]-o['offset']
    t,u,v=cash.T
    return np.column_stack((t+o['ds']*u,u,v-o['dh']*u))


def moments(y):
    t,u,v=y.T
    return np.column_stack((t,u,v,t*t,u*u,v*v,t*u,t*v,u*v))


def black(k,time,vol,side,f):
    s=np.maximum(1.e-8,vol*np.sqrt(np.maximum(time,0)))
    z=np.log(f/k)/s+.5*s
    return side*(f*ndtr(side*z)-k*ndtr(side*(z-s)))


def physics(o):
    # Shared price and volatility shocks preserve cancellation for adjacent strikes.
    days,hor=o['days'],o['horizon']
    t0=days/365.
    t1=np.maximum(days-hor,0)/365.
    risk=o['risk']
    result=np.zeros((len(days),9))
    for move,weight in [(0,.29),(-.70,.23),(.70,.23),(-1.65,.1065),(1.65,.1065),(-3.7,.021), (3.7,.016)]:
        ret=np.expm1(move*o['atm']*np.sqrt(hor/252))
        f=1+ret
        for vshock,wv in [(-.16,.25),(0,.50),(.16,.25)]:
            change=np.exp(np.clip(vshock*np.sqrt(hor)-2.0*ret,-.65,.65))
            def residual(k,iv,cp,delta):
                initial=black(k,t0,iv,cp,1.)
                terminal=black(k,t1,iv*change,cp,f)
                return (terminal-initial-delta*ret)*1.e4/risk
            t=residual(o['fk'],o['iv'],o['side'],o['ds'])
            v=-residual(o['hfk'],o['hiv'],o['hs'],o['dh'])
            u=-ret*1.e4/risk
            result+=weight*wv*moments(np.column_stack((t,u,v)))
    return result


def fit_forest(X,Y,spec):
    # Bounded training shocks stabilize the local moment estimator. Test P&L is unbounded.
    bounded=np.clip(Y,-9.,9.)
    v=moments(bounded)
    scale=np.maximum(np.std(v,axis=0),0.04)
    tree=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=spec['leaf'],
                             max_depth=13,max_features=.75,random_state=49173,n_jobs=1)
    tree.fit(X,v/scale)
    return tree,scale


def quadratics(o,raw):
    mu=raw[:,:3]
    mt,mu_u,mv=mu.T
    tt,uu,vv,tu,tv,uv=raw[:,3:].T
    # The three tradable legs in normalized units are t=T-ds*U+t0,
    # u=U+u0, v=V+dh*U+v0.
    ds,dh=o['ds'],o['dh']
    x,y,z=o['offset'].T
    a=mt-ds*mu_u; b=mu_u; c=mv+dh*mu_u
    return (tt+ds*ds*uu-2*ds*tu+2*x*a+x*x,
            uu+2*y*b+y*y,
            vv+dh*dh*uu+2*dh*uv+2*z*c+z*z,
            tu-ds*uu+x*b+y*a+x*y,
            tv+dh*tu-ds*uv-ds*dh*uu+x*c+z*a+x*z,
            uv+dh*uu+y*c+z*b+y*z)


def solve(o,raw,canonical=False,penalty=.03):
    tt,uu,vv,tu,tv,uv=quadratics(o,raw)
    # A ridge toward the delta/vega hedge is strongest when estimated risk is singular.
    sg=o['sign']; ds=o['ds']; dh=o['dh']
    q0=np.minimum(1.6,o['qratio'])/(1+o['width'])
    p=penalty
    uu=uu+p
    vv=vv+p*(.2+dh*dh)
    uv=uv+p*dh
    tu=tu-p*ds
    tv=tv-p*(ds*dh+.2*q0)
    tt=tt+p*(ds*ds+.2*q0*q0)
    cap=lambda h: sg*np.clip(sg*h,0.,3.)
    best=np.full(len(ds),np.inf); besth=np.zeros(len(ds)); bestq=besth.copy()
    def consider(h,q):
        cost=tt+uu*h*h+vv*q*q+2*(uv*h*q+tu*h+tv*q)
        choose=cost<best
        best[choose]=cost[choose];besth[choose]=h[choose];bestq[choose]=q[choose]
    if canonical:
        qlin=(dh*tu-tv-ds*(uv-dh*uu))/np.maximum(vv+dh*dh*uu-2*dh*uv,1.e-10)
        qs=[qlin,np.zeros_like(ds),np.full_like(ds,2.)]
        for h in [np.zeros_like(ds),3.*sg]:
            knot=np.divide(ds-h,dh,out=np.zeros_like(ds),where=np.abs(dh)>1e-10)
            qs.extend([knot,-(tv+uv*h)/np.maximum(vv,1e-10)])
        for q in qs:
            q=np.clip(q,0.,2.); consider(cap(ds-dh*q),q)
    else:
        det=np.maximum(uu*vv-uv*uv,1.e-10)
        q=np.clip((uv*tu-uu*tv)/det,0.,2.)
        for qq in (q,np.zeros_like(ds),np.full_like(ds,2.)):
            consider(cap(-(tu+uv*qq)/np.maximum(uu,1.e-10)),qq)
        for hh in (np.zeros_like(ds),3.*sg):
            consider(hh,np.clip(-(tv+uv*hh)/np.maximum(vv,1.e-10),0.,2.))
    return besth,bestq,best
