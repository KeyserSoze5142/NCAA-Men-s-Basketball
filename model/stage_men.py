from model import *
from feats import *
import json, pickle
from sklearn.linear_model import Ridge, QuantileRegressor, LinearRegression
P=json.load(open('params.json'))
pr,fins=run_all(P)
pr=pr.sort_values(['date','game_id']).reset_index(drop=True)
for c in ['home_id','away_id','game_id']: pr[c]=pr[c].astype('int64')
per=pd.concat([pd.read_parquet(R+f'mbb/schedules/parquet/mbb_schedule_{y}.parquet',columns=['game_id','status_period','home_conference_id','away_conference_id']) for y in range(2021,2028)]).drop_duplicates('game_id')
per['game_id']=per.game_id.astype('int64');pr=pr.merge(per,on='game_id',how='left');pr['ot']=(pd.to_numeric(pr.status_period,errors='coerce')>2)
gp={};last={};form={};lastot={};F=[]
for r in pr.itertuples():
    h=(r.season,r.home_id);a=(r.season,r.away_id);fh=form.get(h,[]);fa=form.get(a,[])
    oth=1 if (h in lastot and (r.date-lastot[h]).days<=3) else 0;ota=1 if (a in lastot and (r.date-lastot[a]).days<=3) else 0
    F.append((gp.get(h,0),gp.get(a,0),min((r.date-last[h]).days,10) if h in last else 10,min((r.date-last[a]).days,10) if a in last else 10,np.mean(fh[-5:]) if fh else 0,np.mean(fa[-5:]) if fa else 0,oth,ota))
    if r.done:
        gp[h]=gp.get(h,0)+1;gp[a]=gp.get(a,0)+1;last[h]=r.date;last[a]=r.date
        res=np.clip(r.hm-r.pm,-30,30);form.setdefault(h,[]).append(res);form.setdefault(a,[]).append(-res)
        if r.ot: lastot[h]=r.date;lastot[a]=r.date
pr[['gph','gpa','resth','resta','formh','forma','oth','ota']]=pd.DataFrame(F,index=pr.index)
pr['neutral']=pr.neutral.astype(int);pr['mingp']=pr[['gph','gpa']].min(axis=1);pr['pm_x_early']=pr.pm*np.exp(-pr.mingp/6);pr['formd']=pr.formh-pr.forma
pr['otd']=pr.oth-pr.ota;pr['b2b_h']=(pr.resth<=1).astype(int);pr['b2b_a']=(pr.resta<=1).astype(int)
pr['alt']=(pr.home_location.isin(HIGH)&(pr.neutral==0)&~pr.away_location.isin(HIGH)).astype(int)
# four factors
bf=box_feats(range(2021,2028));bf['game_id']=bf.game_id.astype('int64');bf['team_id']=bf.team_id.astype('int64')
ff=['efg','tov','orb','ftr','d_efg','d_tov','d_orb','d_ftr']
# latest state per team for unplayed games
for side,idc in [('h','home_id'),('a','away_id')]:
    m=bf.rename(columns={c:f'{side}_{c}' for c in ff}).rename(columns={'team_id':idc})[['game_id',idc]+[f'{side}_{c}' for c in ff]]
    pr=pr.merge(m,on=['game_id',idc],how='left')
# fill unplayed with season-to-date (recompute from full sums): approximate with last available row per team this season
lastrow=bf[bf.game_id.isin(pr[pr.season==2027].game_id)].groupby('team_id').tail(1).set_index('team_id')
for side,idc in [('h','home_id'),('a','away_id')]:
    for c in ff:
        col=f'{side}_{c}';mis=pr[col].isna()
        pr.loc[mis,col]=pr.loc[mis,idc].map(lastrow[c])
for c in ff: pr[f'h_{c}']=pr[f'h_{c}'].fillna(bf[c].mean());pr[f'a_{c}']=pr[f'a_{c}'].fillna(bf[c].mean())
pr['x_efg']=(pr.h_efg-pr.a_d_efg)-(pr.a_efg-pr.h_d_efg);pr['x_tov']=(pr.h_tov-pr.a_d_tov)-(pr.a_tov-pr.h_d_tov);pr['x_orb']=(pr.h_orb-pr.a_d_orb)-(pr.a_orb-pr.h_d_orb);pr['x_ftr']=(pr.h_ftr-pr.a_d_ftr)-(pr.a_ftr-pr.h_d_ftr)
pr['s_efg']=pr.h_efg+pr.a_efg+pr.h_d_efg+pr.a_d_efg;pr['s_tov']=pr.h_tov+pr.a_tov+pr.h_d_tov+pr.a_d_tov;pr['s_ftr']=pr.h_ftr+pr.a_ftr+pr.h_d_ftr+pr.a_d_ftr;pr['s_orb']=pr.h_orb+pr.a_orb+pr.h_d_orb+pr.a_d_orb
# injuries
inj=injury_feats(range(2022,2028));inj['team_id']=inj.team_id.astype('int64');inj['game_id']=inj.game_id.astype('int64')
nxt=inj[(inj.game_id==-1)&(inj.season==2027)].set_index('team_id')
for side,idc in [('h','home_id'),('a','away_id')]:
    m=inj[inj.game_id!=-1].rename(columns={'team_id':idc,'n_out':f'out_{side}','out_note':f'note_{side}'})[['game_id',idc,f'out_{side}',f'note_{side}']]
    pr=pr.merge(m,on=['game_id',idc],how='left')
    mis=pr[f'out_{side}'].isna()&(pr.season==2027)&~pr.done
    pr.loc[mis,f'note_{side}']=pr.loc[mis,idc].map(nxt.out_note);pr.loc[mis,f'out_{side}']=pr.loc[mis,idc].map(nxt.n_out)
    pr[f'out_{side}']=pr[f'out_{side}'].fillna(0);pr[f'note_{side}']=pr[f'note_{side}'].fillna('')
pr['outd']=pr.out_a-pr.out_h   # positive helps home
ok=pr.done&~pr.nond1
tr=pr[ok&pr.season.between(2022,2025)];te=pr[ok&(pr.season==2026)]
def ev(name,pm,x,pt=None):
    s=f"{name:34s} n={len(x)} marginMAE={np.abs(pm-x.hm).mean():.3f} winner={(np.sign(pm)==np.sign(x.hm)).mean():.4f}"
    if pt is not None: s+=f" totalMAE={np.abs(pt-x.tot).mean():.3f}"
    print(s)
f2=['x_efg','x_tov','x_orb','x_ftr','neutral']
m2=Ridge(alpha=0.01).fit(tr[f2],tr.hm);pr['m2']=m2.predict(pr[f2]);tr=pr.loc[tr.index];te=pr.loc[te.index]
ev('1 ratings only (2026 holdout)',te.pm,te,te.pt);ev('2 second forecast (four factors)',te.m2,te)
steps=[('ratings calibrated',['pm','pm_x_early']),('+ second forecast',['pm','pm_x_early','m2']),('+ form/rest',['pm','pm_x_early','m2','formd','resth','resta']),('+ injuries',['pm','pm_x_early','m2','formd','resth','resta','outd']),('+ altitude, OT fatigue',['pm','pm_x_early','m2','formd','resth','resta','outd','alt','otd'])]
for nm,cols in steps:
    lr=LinearRegression().fit(tr[cols],tr.hm);ev('  '+nm,lr.predict(te[cols]),te)
full=steps[-1][1]
lr=LinearRegression().fit(tr[full],tr.hm);print('mean-fit coefs',dict(zip(full,lr.coef_.round(3))),round(lr.intercept_,3))
sub=tr.sample(9000,random_state=1)
qr=QuantileRegressor(quantile=0.5,alpha=0,solver='highs').fit(sub[full],sub.hm);ev('  median fit (final)',qr.predict(te[full]),te);print('median coefs',dict(zip(full,qr.coef_.round(3))),round(qr.intercept_,3))
ft=['pt','pposs','mingp','s_efg','s_tov','s_ftr','s_orb'];lt=LinearRegression().fit(tr[ft],tr.tot);ev('totals',qr.predict(te[full]),te,lt.predict(te[ft]))
res=te.hm-qr.predict(te[full]);print('resid sd',res.std().round(2),'MAD-sd',(1.4826*res.abs().median()).round(2))
for mo,nm in [([11],'Nov'),([12],'Dec'),([1,2],'Jan-Feb'),([3,4],'Mar+')]:
    z=te[te.date.dt.month.isin(mo)];ev('   '+nm,qr.predict(z[full]),z,lt.predict(z[ft]))
# production refit on 2022-2026
trf=pr[ok&pr.season.between(2022,2026)]
m2=Ridge(alpha=0.01).fit(trf[f2],trf.hm);pr['m2']=m2.predict(pr[f2]);trf=pr.loc[trf.index]
qr=QuantileRegressor(quantile=0.5,alpha=0,solver='highs').fit(trf.sample(12000,random_state=2)[full],trf.sample(12000,random_state=2).hm);lt=LinearRegression().fit(trf[ft],trf.tot)
pr['margin']=qr.predict(pr[full])
side=pr.home_conference_id.notna().astype(int)-pr.away_conference_id.notna().astype(int)
zz=pr[pr.done&pr.nond1&(side!=0)&pr.season.between(2022,2026)];nb=float(((zz.hm-zz.margin)*side[zz.index]).median());print('non-D1 opponent correction',round(nb,2),'pts, n',len(zz))
pr['margin']=pr.margin+nb*side*pr.nond1.astype(int)
pr['total']=lt.predict(pr[ft]);sd=float((trf.hm-qr.predict(trf[full])).std());pr['wp']=norm.cdf(pr.margin/sd)
print('PROD coefs',dict(zip(full,qr.coef_.round(3))),round(qr.intercept_,3),'sd',round(sd,2))
z=pr[ok&(pr.season==2027)];ev('2026-27 season to date',z.margin,z,z.total)
# calibration of wp on 2027
zz=z.assign(b=pd.cut(z.wp.where(z.wp>=.5,1-z.wp),[.5,.6,.7,.8,.9,.97,1.0]),w=((z.hm>0)==(z.wp>=.5)));print(zz.groupby('b',observed=True).agg(n=('w','size'),pred=('wp',lambda s: s.where(s>=.5,1-s).mean()),actual=('w','mean')).round(3).to_string())
pr.to_parquet('pred_men.parquet');pickle.dump(dict(fins=fins[2027],sd=sd,coefs=dict(zip(full,qr.coef_)),icpt=qr.intercept_),open('state_men.pkl','wb'))
