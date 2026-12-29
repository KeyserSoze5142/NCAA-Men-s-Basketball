import pandas as pd, numpy as np, json, sys
import os
R=os.environ.get('DATA_DIR','data/hoopR-mbb-data').rstrip('/')+'/'
def load(season):
    s=pd.read_parquet(R+f'mbb/schedules/parquet/mbb_schedule_{season}.parquet')
    s=s[['game_id','game_date','neutral_site','home_id','away_id','home_location','away_location','home_score','away_score','status_type_completed','season_type']].copy()
    s['date']=pd.to_datetime(s.game_date).dt.tz_localize(None).dt.normalize()
    for c in ['home_score','away_score']: s[c]=pd.to_numeric(s[c],errors='coerce')
    b=pd.read_parquet(R+f'mbb/team_box/parquet/team_box_{season}.parquet')
    for c in ['field_goals_attempted','offensive_rebounds','free_throws_attempted','total_turnovers','turnovers']:
        if c in b: b[c]=pd.to_numeric(b[c],errors='coerce')
    to=b['total_turnovers'].fillna(b['turnovers']) if 'total_turnovers' in b else b['turnovers']
    b['poss']=b.field_goals_attempted-b.offensive_rebounds+to+0.44*b.free_throws_attempted
    p=b.groupby('game_id').poss.mean().rename('poss')
    s=s.merge(p,left_on='game_id',right_index=True,how='left')
    s['season']=season
    return s.drop_duplicates('game_id').sort_values('date')
if __name__=='__main__':
    G=pd.concat([load(y) for y in range(2021,2028)])
    G['neutral']=G.neutral_site.fillna(False).astype(bool)
    G.loc[(G.poss<45)|(G.poss>105),'poss']=np.nan
    G.to_parquet('games.parquet')
    d=G[G.status_type_completed==True]
    print(d.groupby('season').agg(n=('game_id','size'),box=('poss',lambda x:x.notna().mean()),poss=('poss','mean'),pts=('home_score','mean'),hm=('home_score',lambda x:0)).round(2))
    print((d.home_score-d.away_score)[~d.neutral].mean(), (d.home_score-d.away_score).std())
