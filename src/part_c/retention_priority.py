import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd,joblib
from revenue_utils import ROOT,REVENUE_FEATURES,dataset
all_features=pd.read_csv(ROOT/'data/clean/churn_features.csv')
scores=pd.read_csv(ROOT/'outputs/test_scores.csv');segments=pd.read_csv(ROOT/'outputs/segments.csv');d=dataset();model=joblib.load(ROOT/'outputs/ridge_revenue.joblib')
priority=scores.merge(all_features[['subscriber_id']+REVENUE_FEATURES],on='subscriber_id',how='left');priority['predicted_next_recharge_inr']=np.maximum(model.predict(priority[REVENUE_FEATURES]),0);priority['revenue_at_risk_inr']=priority.churn_probability*priority.predicted_next_recharge_inr;priority=priority.merge(segments[['subscriber_id','segment_name']],on='subscriber_id',how='left').sort_values('revenue_at_risk_inr',ascending=False).head(15)
priority.to_csv(ROOT/'outputs/retention_priority.csv',index=False);print(priority.to_string(index=False));print('Top15 revenue at risk INR',priority.revenue_at_risk_inr.sum(),'actual churners',priority.churned.sum())
