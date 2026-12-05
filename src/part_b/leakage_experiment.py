import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score
from churn_utils import ROOT, split_data, make_preprocessor

df=pd.read_csv(ROOT/'data/clean/churn_features.csv')
subs=pd.read_csv(ROOT/'data/clean/subscribers.csv')
df=df.merge(subs[['subscriber_id','closure_request_logged','next_cycle_recharge_inr']],on='subscriber_id',how='left')
X=df.drop(columns=['subscriber_id','churned','closure_request_logged','next_cycle_recharge_inr']); y=df.churned.astype(int)
Xtr,Xv,Xte,ytr,yv,yte=split_data()
L=df.drop(columns=['subscriber_id','churned']); Ltr=L.loc[Xtr.index]; Lv=L.loc[Xv.index]
for name,a,b in [('clean',Xtr,Xv),('leaky',Ltr,Lv)]:
 if name == 'leaky':
  from sklearn.compose import ColumnTransformer
  from sklearn.impute import SimpleImputer
  from sklearn.preprocessing import OneHotEncoder,StandardScaler
  from sklearn.pipeline import Pipeline as P
  nums=a.select_dtypes(include='number').columns.tolist(); cats=[c for c in a.columns if c not in nums]
  prep=ColumnTransformer([('num',P([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),('cat',P([('imputer',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cats)])
 else: prep=make_preprocessor()
 p=Pipeline([('prep',prep),('model',RandomForestClassifier(n_estimators=100,random_state=42))]);p.fit(a,ytr); pred=p.predict(b)
 print(name,'accuracy',round(accuracy_score(yv,pred),3),'churn_f1',round(f1_score(yv,pred),3))
print('Leakage columns excluded from all final models:', ['closure_request_logged','next_cycle_recharge_inr'])
