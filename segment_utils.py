from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
ROOT=Path(__file__).resolve().parent
FEATURES=['tenure_months','hours_watched_per_week','monthly_recharge_inr']
NAMES=['Budget / Regular','Loyal / Engaged','Premium','At-Risk']
def fit_segments():
 d=pd.read_csv(ROOT/'data/clean/churn_features.csv');scaler=StandardScaler();x=scaler.fit_transform(d[FEATURES]);km=KMeans(n_clusters=4,n_init=10,random_state=42);d['segment_id']=km.fit_predict(x)
 p=d.groupby('segment_id').agg(customer_count=('subscriber_id','count'),avg_tenure=('tenure_months','mean'),avg_watching_hours=('hours_watched_per_week','mean'),avg_monthly_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
 # Business labels are assigned from observed profiles, not arbitrary cluster IDs.
 at_risk=int(p.sort_values(['churn_rate','customer_count'],ascending=[False,False]).iloc[0].segment_id)
 remaining=p[p.segment_id!=at_risk];premium=int(remaining.sort_values('avg_monthly_recharge',ascending=False).iloc[0].segment_id);remaining=remaining[remaining.segment_id!=premium]
 loyal=int(remaining.sort_values(['avg_tenure','avg_watching_hours'],ascending=False).iloc[0].segment_id);budget=int(remaining[remaining.segment_id!=loyal].iloc[0].segment_id)
 mapping={budget:'Budget / Regular',loyal:'Loyal / Engaged',premium:'Premium',at_risk:'At-Risk'}
 return d,p,mapping,scaler,km
