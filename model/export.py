import pandas as pd, numpy as np, pickle, json, os, datetime
pr=pd.read_parquet('pred_men.parquet');st=pickle.load(open('state_men.pkl','rb'));fin,misc=st['fins'];sd=st['sd']
G=pd.read_parquet('games.parquet');G=G[G.season==2027]
name={}
for r in G.itertuples(): name[int(r.home_id)]=r.home_location;name[int(r.away_id)]=r.away_location
d=pr[(pr.season==2027)&pr.done]
w={};l={}
for r in d.itertuples():
    hw=r.hm>0
    for t,won in [(r.home_id,hw),(r.away_id,not hw)]:
        (w if won else l)[t]=(w if won else l).get(t,0)+1
import re,difflib
x7=pr[pr.season==2027];cf=pd.concat([x7[['home_id','home_conference_id']].set_axis(['id','conf'],axis=1),x7[['away_id','away_conference_id']].set_axis(['id','conf'],axis=1)]).dropna().groupby('id').conf.agg(lambda s:s.mode().iloc[0])
tv=pd.read_csv(os.environ.get('DATA_DIR','data/hoopR-mbb-data').rstrip('/')+'/torvik/2027_team_results.csv')
nz=lambda s: re.sub(r'[^a-z ]','',s.lower().replace('state','st').replace('saint','st')).strip()
tvmap={nz(a):b for a,b in zip(tv.team,tv.conf)}
votes={}
for t,c in cf.items():
    n=nz(name.get(int(t),''))
    if n in tvmap: votes.setdefault(c,[]).append(tvmap[n])
cname={c:pd.Series(v).mode().iloc[0] for c,v in votes.items()}
print('conf map',cname)
d1=[int(t) for t in fin if int(t) in cf.index]
ob=np.mean([fin[t][0] for t in fin if int(t) in cf.index]);db=np.mean([fin[t][1] for t in fin if int(t) in cf.index]);mu2=misc['mu']+ob-db;print('recenter',ob,db,mu2)
rows=[]
for t,(o,dd,tt) in fin.items():
    t=int(t)
    if t not in name: continue
    g=w.get(t,0)+l.get(t,0)
    if t not in cf.index: continue
    o-=ob;dd-=db
    rows.append(dict(id=t,team=name[t],w=w.get(t,0),l=l.get(t,0),em=round(o+dd,1),o=round(mu2+o,1),d=round(mu2-dd,1),conf=cname.get(cf[t],''),t=round(misc['mut']+tt,1),g=g))
rt=pd.DataFrame(rows).sort_values('em',ascending=False).reset_index(drop=True);rt['rk']=rt.index+1
rk=dict(zip(rt.id,rt.rk))
print(len(rt));print(rt.head(12).to_string());print(rt.tail(3).to_string());print(misc)
last=pr[(pr.season==2027)&pr.done].date.max()
x=pr[(pr.season==2027)&(pr.date>=last-pd.Timedelta(days=21))&(pr.date<=last+pd.Timedelta(days=10))&(pr.home_id>0)&(pr.away_id>0)].copy()
tmz=pd.read_parquet(os.environ.get('DATA_DIR','data/hoopR-mbb-data').rstrip('/')+'/mbb/schedules/parquet/mbb_schedule_2027.parquet',columns=['game_id','game_date_time','time_valid']).drop_duplicates('game_id')
tmz['game_id']=tmz.game_id.astype('int64');x=x.merge(tmz,on='game_id',how='left')
x['tm']=[t.strftime('%-I:%M %p') if (v is True or v==True) and pd.notna(t) else 'TBD' for t,v in zip(x.game_date_time,x.time_valid)]
x['tsort']=[t.hour*60+t.minute if pd.notna(t) else 9999 for t in x.game_date_time]
x['hs']=(x.total+x.margin)/2;x['as_']=(x.total-x.margin)/2
games=[]
for r in x.sort_values(['date','tsort','home_location']).itertuples():
    games.append(dict(tm=r.tm,c=[cname.get(cf.get(r.away_id),''),cname.get(cf.get(r.home_id),'')],d=r.date.strftime('%Y-%m-%d'),a=r.away_location,h=r.home_location,ar=int(rk.get(r.away_id,0)),hr=int(rk.get(r.home_id,0)),n=int(r.neutral),m=round(float(r.margin),1),t=round(float(r.total),1),p=round(float(r.pposs)),wp=round(float(r.wp)*100,1),hs=round(float(r.hs),1),as_=round(float(r.as_),1),
        na=(r.away_location+': '+r.note_a) if r.note_a else '',nh=(r.home_location+': '+r.note_h) if r.note_h else '',done=int(bool(r.done)),fa=(int(r.away_score) if r.done else None),fh=(int(r.home_score) if r.done else None)))
print(len(games),sum(g['done'] for g in games),games[-1])
json.dump(dict(asof=last.strftime('%Y-%m-%d'),built=datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'),sd=round(sd,2),ratings=rt[['rk','team','conf','w','l','em','o','d','t','g']].to_dict('records'),games=games),open('../docs/data.json','w'),separators=(',',':'))
print('exported',len(games),'games')
