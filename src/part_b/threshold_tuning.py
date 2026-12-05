import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json, numpy as np, pandas as pd, joblib
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score
from churn_utils import ROOT,split_data
Xtr,Xv,Xte,ytr,yv,yte=split_data(); out={}
for name in ['logistic','random_forest']:
 model=joblib.load(ROOT/f'outputs/{name}_tuned.joblib'); prob=model.predict_proba(Xv)[:,1]; rows=[]
 for t in np.round(np.arange(.10,.901,.05),2):
  pred=(prob>=t).astype(int);tn,fp,fn,tp=confusion_matrix(yv,pred,labels=[0,1]).ravel();cost=1200*fn+300*fp
  rows.append({'threshold':float(t),'cost':int(cost),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'precision':precision_score(yv,pred,zero_division=0),'recall':recall_score(yv,pred,zero_division=0),'f1':f1_score(yv,pred,zero_division=0)})
 best=min(rows,key=lambda r:(r['cost'],r['threshold']));out[name]={'best':best,'curve':rows};pd.DataFrame(rows).to_csv(ROOT/f'outputs/{name}_threshold_curve.csv',index=False);print(name,'best validation threshold',best)
(ROOT/'outputs/thresholds.json').write_text(json.dumps(out,indent=2))
