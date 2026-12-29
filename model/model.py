import pandas as pd, numpy as np, sys, itertools
from scipy.stats import norm
G=pd.read_parquet('games.parquet')
G=G[G.home_id.notna()&G.away_id.notna()].copy()
G['done']=(G.status_type_completed==True)&G.home_score.notna()&(G.home_score+G.away_score>40)

def run_season(g, prior, P, prior_d1=frozenset()):
    """walk-forward: for each date predict with ratings fit on prior dates. prior: dict team->(o,d,t)"""
    lam,lam_t,hl=P['lam'],P['lam_t'],P['hl']
    done=g[g.done]
    cnt=pd.concat([done.home_id,done.away_id]).value_counts()
    allc=pd.concat([g.home_id,g.away_id]).value_counts()
    d1=set(allc[allc>=12].index)|set(prior_d1)&set(allc[allc>=8].index)
    d1={t for t in d1 if float(t)>0}
    others=sorted(t for t in allc.index if t not in d1 and float(t)>0)
    teams=sorted(d1)+others+['NOND1']; ix={t:i for i,t in enumerate(teams)}; n=len(teams)
    gi=lambda t: ix.get(t,n-1)
    o0=np.zeros(n);d0=np.zeros(n);t0=np.zeros(n)
    for t,i in ix.items():
        if t in prior: o0[i],d0[i],t0[i]=prior[t]
        elif t=='NOND1' or t not in d1: o0[i],d0[i]=P['nond1'],P['nond1']
        else: o0[i],d0[i]=P['newd1'],P['newd1']
    mu=P['mu'];mut=P['mut']
    # params: [o(n), d(n), hca, mu_adj]
    K=2*n+2
    rows=[];preds=[]
    dates=sorted(g.date.unique())
    A=np.zeros((K,K));b=np.zeros(K);At=np.zeros((n+1,n+1));bt=np.zeros(n+1);nobs=0
    for D in dates:
        day=g[g.date==D]
        # fit
        if nobs>0:
            reg=np.r_[np.full(2*n,lam),P['lam_h'],P['lam_mu']]
            A2=A.copy();A2[np.diag_indices(K)]+=reg
            sol=np.linalg.solve(A2,b)
            o=o0+sol[:n];d=d0+sol[n:2*n];h=P['hca']+sol[2*n];m=mu+sol[2*n+1]
            At2=At.copy();At2[np.diag_indices(n+1)]+=np.r_[np.full(n,lam_t),P['lam_mu']]
            st=np.linalg.solve(At2,bt); tt=t0+st[:n]; mt=mut+st[n]
        else:
            o,d,tt,h,m,mt=o0,d0,t0,P['hca'],mu,mut
        for r in day.itertuples():
            i,j=gi(r.home_id),gi(r.away_id); hh=0 if r.neutral else 1
            ph=m+o[i]-d[j]+hh*h/2; pa=m+o[j]-d[i]-hh*h/2; ps=mt+tt[i]+tt[j]
            preds.append((r.game_id,ps*(ph-pa)/100,ps*(ph+pa)/100,ps,o[i]-o0[i]*0,d[i],o[j],d[j],(r.home_id not in d1) or (r.away_id not in d1)))
        for r in day[day.done].itertuples():
            i,j=gi(r.home_id),gi(r.away_id); hh=0 if r.neutral else 1
            ps=r.poss if r.poss==r.poss else (mut)
            cap=P['cap']
            yh=np.clip(100*r.home_score/ps,mu-cap,mu+cap);yaw=np.clip(100*r.away_score/ps,mu-cap,mu+cap)
            # residual relative to prior
            for (ii,jj,hv,yy) in ((i,j,hh/2,yh-(mu+o0[i]-d0[j]+hh*P['hca']/2)),(j,i,-hh/2,yaw-(mu+o0[j]-d0[i]-hh*P['hca']/2))):
                idx=[ii,n+jj,2*n,2*n+1];v=np.array([1,-1,hv,1.0])
                A[np.ix_(idx,idx)]+=np.outer(v,v); b[idx]+=v*yy
            nobs+=1
            if r.poss==r.poss:
                idx=[i,j,n]; At[np.ix_(idx,idx)]+=1; bt[idx]+=r.poss-(mut+t0[i]+t0[j])
    # final ratings
    fin={t:(o[ix[t]],d[ix[t]],tt[ix[t]]) for t in teams if t!='NOND1'} if nobs>0 else {}
    pr=pd.DataFrame(preds,columns=['game_id','pm','pt','pposs','oh','dh','oa','da','nond1'])
    return pr,fin,dict(hca=h,mu=m,mut=mt,d1=d1)

def run_all(P,seasons=range(2021,2028),verbose=False):
    prior={};out=[];fins={};pd1=frozenset()
    for y in seasons:
        g=G[G.season==y]
        pr,fin,misc=run_season(g,prior,P,pd1);pd1=frozenset(misc['d1'])
        pr['season']=y;out.append(pr);fins[y]=(fin,misc)
        prior={t:(P['rho']*v[0],P['rho']*v[1],P['rho_t']*v[2]) for t,v in fin.items()}
    pr=pd.concat(out).merge(G[['game_id','date','home_location','away_location','home_score','away_score','neutral','done','home_id','away_id']],on='game_id')
    pr['hm']=pr.home_score-pr.away_score;pr['tot']=pr.home_score+pr.away_score
    return pr,fins
P0=dict(lam=3.2,lam_t=3.0,hl=None,mu=104.0,mut=68.7,hca=5.0,lam_h=0.05,lam_mu=0.05,rho=0.85,rho_t=0.8,nond1=-28.0,newd1=-6.0,cap=45.0)
def score(pr,seasons,d1only=True):
    x=pr[pr.done&pr.season.isin(seasons)]
    if d1only: x=x[~x.nond1]
    return (x.pm-x.hm).abs().mean(),(x.pt-x.tot).abs().mean(),(np.sign(x.pm)==np.sign(x.hm)).mean(),len(x)
if __name__=='__main__':
    import time;t=time.time()
    pr,f=run_all(P0);print(time.time()-t)
    for s in range(2022,2028): print(s,[round(v,3) for v in score(pr,[s])])
    x=pr[pr.done&~pr.nond1&pr.season.between(2022,2026)]
    nov=x[x.date.dt.month==11];print('nov MAE',(nov.pm-nov.hm).abs().mean(),'bias slope',np.polyfit(nov.pm,nov.hm,1))
    print('all slope',np.polyfit(x.pm,x.hm,1), 'tot slope',np.polyfit(x.pt,x.tot,1))
    pr.to_parquet('pred_base.parquet')
