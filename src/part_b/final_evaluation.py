import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json,joblib,numpy as np,pandas as pd
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score
from churn_utils import ROOT,split_data,load_data
Xtr,Xv,Xte,ytr,yv,yte=split_data(); df=load_data(); threshold_data=json.loads((ROOT/'outputs/thresholds.json').read_text())
# Selection is strictly by validation cost; tie-break on stronger CV F1.
tuning=json.loads((ROOT/'outputs/tuning_summary.json').read_text())
selected=min(['logistic','random_forest'],key=lambda n:(threshold_data[n]['best']['cost'],-tuning[n]['best_cv_f1']))
model=joblib.load(ROOT/f'outputs/{selected}_tuned.joblib'); threshold=threshold_data[selected]['best']['threshold']
prob=model.predict_proba(Xte)[:,1]; pred=(prob>=threshold).astype(int);tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel();cost=1200*fn+300*fp
reload_path=ROOT/'outputs/churn_model.joblib';joblib.dump(model,reload_path);loaded=joblib.load(reload_path);assert np.array_equal(pred,(loaded.predict_proba(Xte)[:,1]>=threshold).astype(int))
rows=[]
for name in ['logistic','random_forest']:
 m=joblib.load(ROOT/f'outputs/{name}_tuned.joblib'); t=threshold_data[name]['best']['threshold'];p=(m.predict_proba(Xte)[:,1]>=t).astype(int);a,b,c,d=confusion_matrix(yte,p,labels=[0,1]).ravel();rows.append({'model':name,'threshold':t,'tn':a,'fp':b,'fn':c,'tp':d,'precision':precision_score(yte,p,zero_division=0),'recall':recall_score(yte,p,zero_division=0),'f1':f1_score(yte,p,zero_division=0),'cost_inr':1200*c+300*b})
pd.DataFrame(rows).to_csv(ROOT/'outputs/test_model_comparison.csv',index=False)
score=pd.DataFrame({'subscriber_id':df.loc[Xte.index,'subscriber_id'].values,'churn_probability':prob,'churned':yte.values});score.to_csv(ROOT/'outputs/test_scores.csv',index=False)
summary={'selected_model':selected,'threshold':threshold,'test':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred,zero_division=0),'f1':f1_score(yte,pred,zero_division=0),'cost_inr':int(cost),'no_action_cost_inr':int(yte.sum()*1200),'offer_everyone_cost_inr':int((len(yte)-yte.sum())*300)},'reload_predictions_identical':True}
(ROOT/'outputs/final_model_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(pd.read_csv(ROOT/'outputs/test_model_comparison.csv').to_string(index=False))
