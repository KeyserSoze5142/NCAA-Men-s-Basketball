import pandas as pd, numpy as np
import os
R=os.environ.get('DATA_DIR','data/hoopR-mbb-data').rstrip('/')+'/'
HIGH={'Wyoming','Air Force','Northern Arizona','Southern Utah','Colorado','New Mexico','Denver','Northern Colorado','Colorado State','Montana State','Utah State','Weber State','Utah','BYU','Utah Valley','Nevada','Idaho State','Montana','Boise State','UTEP','New Mexico State','Texas Tech','Utah Tech'}
def box_feats(seasons):
    out=[]
    for y in seasons:
        b=pd.read_parquet(R+f'mbb/team_box/parquet/team_box_{y}.parquet')
        num=['field_goals_made','field_goals_attempted','three_point_field_goals_made','free_throws_attempted','offensive_rebounds','defensive_rebounds','total_turnovers','turnovers','team_score']
        for c in num:
            if c in b: b[c]=pd.to_numeric(b[c],errors='coerce')
        b['to']=b['total_turnovers'].fillna(b['turnovers']) if 'total_turnovers' in b else b['turnovers']
        k=b[['game_id','game_date','team_id','opponent_team_id','field_goals_made','field_goals_attempted','three_point_field_goals_made','free_throws_attempted','offensive_rebounds','defensive_rebounds','to']].copy()
        k.columns=['game_id','date','team_id','opp_id','fgm','fga','tpm','fta','orb','drb','to']
        o=k.rename(columns={c:'o_'+c for c in ['fgm','fga','tpm','fta','orb','drb','to']}).drop(columns=['date','opp_id']).rename(columns={'team_id':'opp_id'})
        k=k.merge(o,on=['game_id','opp_id']);k['season']=y;out.append(k)
    k=pd.concat(out);k['date']=pd.to_datetime(k.date);k=k.sort_values(['season','team_id','date','game_id'])
    cols=['fgm','fga','tpm','fta','orb','drb','to','o_fgm','o_fga','o_tpm','o_fta','o_orb','o_drb','o_to']
    cs=k.groupby(['season','team_id'])[cols].cumsum()-k[cols]   # before game
    n=k.groupby(['season','team_id']).cumcount()
    f=pd.DataFrame({'game_id':k.game_id,'team_id':k.team_id,'n':n})
    # shrink toward league means with 3 games of prior
    def rate(num,den,prior,w=3*60): return (num+prior*w)/(den+w)
    f['efg']=((cs.fgm+0.5*cs.tpm)+0.49*180)/(cs.fga+180);f['tov']=(cs.to+0.17*210)/(cs.fga-cs.orb+cs.to+0.44*cs.fta+210)
    f['orb']=(cs.orb+0.29*100)/(cs.orb+cs.o_drb+100);f['ftr']=(cs.fta+0.33*180)/(cs.fga+180)
    f['d_efg']=((cs.o_fgm+0.5*cs.o_tpm)+0.49*180)/(cs.o_fga+180);f['d_tov']=(cs.o_to+0.17*210)/(cs.o_fga-cs.o_orb+cs.o_to+0.44*cs.o_fta+210)
    f['d_orb']=(cs.o_orb+0.29*100)/(cs.o_orb+cs.drb+100);f['d_ftr']=(cs.o_fta+0.33*180)/(cs.o_fga+180)
    f['tpr']=(cs.tpm*0+ (cs.tpm+0.0))/(cs.fgm+1)
    return f
def injury_feats(seasons):
    """per team-game: number of top-3 scorers (ppg to date, >=3 GP) who did not play in the team's previous game; names"""
    rows=[]
    for y in seasons:
        p=pd.read_parquet(R+f'mbb/player_box/parquet/player_box_{y}.parquet',columns=['game_id','game_date','athlete_id','athlete_display_name','team_id','minutes','points'])
        p['minutes']=pd.to_numeric(p.minutes,errors='coerce').fillna(0);p['points']=pd.to_numeric(p.points,errors='coerce').fillna(0)
        p=p[p.minutes>0];p['date']=pd.to_datetime(p.game_date)
        for tid,t in p.groupby('team_id'):
            games=t[['game_id','date']].drop_duplicates().sort_values(['date','game_id'])
            gl=list(games.game_id);tot={};gp={};mins={};names=dict(zip(t.athlete_id,t.athlete_display_name));byg={g:d for g,d in t.groupby('game_id')}
            prev=None;misscount={}
            for i,g in enumerate(gl+[None]):
                out_n=0;note=[]
                if prev is not None and i>=3:
                    elig=[a for a in tot if gp[a]>=3 and gp[a]>=0.4*i]
                    top=sorted(elig,key=lambda a:-tot[a]/gp[a])[:3]
                    for a in top:
                        if a not in prev:
                            out_n+=1;note.append(f"{names[a]} {tot[a]/gp[a]:.1f} ppg, {mins[a]/gp[a]:.0f} min (missed {misscount.get(a,0)})")
                rows.append((y,tid,g if g is not None else -1,out_n,'; '.join(note),i))
                if g is None: break
                d=byg[g];cur=set(d.athlete_id)
                for a in tot:
                    misscount[a]=0 if a in cur else misscount.get(a,0)+1
                for a,pt,mn in zip(d.athlete_id,d.points,d.minutes):
                    tot[a]=tot.get(a,0)+pt;gp[a]=gp.get(a,0)+1;mins[a]=mins.get(a,0)+mn
                prev=cur
    return pd.DataFrame(rows,columns=['season','team_id','game_id','n_out','out_note','gp_before'])
