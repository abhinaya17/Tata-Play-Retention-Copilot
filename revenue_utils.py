from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parent
REVENUE_FEATURES=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']
def dataset():
 f=pd.read_csv(ROOT/'data/clean/churn_features.csv');s=pd.read_csv(ROOT/'data/clean/subscribers.csv')
 d=f.merge(s[['subscriber_id','next_cycle_recharge_inr']],on='subscriber_id',how='left')
 d=d[(d.churned==0)&d.next_cycle_recharge_inr.notna()].copy()
 return d

def split():
 d=dataset();X=d[REVENUE_FEATURES];y=d.next_cycle_recharge_inr
 return d,*train_test_split(X,y,test_size=.2,random_state=42)
