"""Build Part B's subscriber predictors through the shared feature builder."""
import sys,sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pandas as pd
from features import build_feature_row
from churn_utils import ROOT
with sqlite3.connect(ROOT/'data/tataplay.db') as conn:
    conn.execute('CREATE INDEX IF NOT EXISTS idx_recharges_subscriber ON recharges(subscriber_id)')
    ids=pd.read_sql_query('SELECT subscriber_id,churned FROM subscribers ORDER BY rowid',conn)
    frames=[build_feature_row(conn,sid) for sid in ids.subscriber_id]
features=pd.concat(frames,ignore_index=True)
features.insert(0,'subscriber_id',ids.subscriber_id.to_numpy());features['churned']=ids.churned.to_numpy()
features.to_csv(ROOT/'data/clean/churn_features.csv',index=False)
print('Saved feature rows:',len(features),'columns:',len(features.columns));print('Target distribution:',features.churned.value_counts().to_dict());print('Missing predictors:',int(features.drop(columns=['subscriber_id','churned']).isna().sum().sum()))
