import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge
from revenue_utils import ROOT,REVENUE_FEATURES,dataset
D=dataset();X=D[REVENUE_FEATURES];y=D.next_cycle_recharge_inr;cv=KFold(n_splits=5,shuffle=True,random_state=42);rows=[]
for name,est in [('Linear',LinearRegression()),('Ridge',Ridge(alpha=.1))]:
 for fold,(tr,te) in enumerate(cv.split(X),1):
  p=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),('model',est)]);p.fit(X.iloc[tr],y.iloc[tr]);rows.append({'model':name,'fold':fold,**dict(zip(REVENUE_FEATURES,p.named_steps['model'].coef_))})
out=pd.DataFrame(rows);out.to_csv(ROOT/'outputs/revenue_coefficient_stability.csv',index=False);print(out.groupby('model')[REVENUE_FEATURES].agg(['mean','std']).round(3).to_string())
