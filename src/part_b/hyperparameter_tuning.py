import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from churn_utils import ROOT,split_data,make_preprocessor
Xtr,Xv,Xte,ytr,yv,yte=split_data(); cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
models={'logistic':(Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=2000))]),{'model__C':[.01,.1,1,10,100]}),'random_forest':(Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(random_state=42))]),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]})}
summary={}
for name,(pipe,grid) in models.items():
 s=GridSearchCV(pipe,grid,scoring='f1',cv=cv,n_jobs=-1,return_train_score=True);s.fit(Xtr,ytr); i=s.best_index_;summary[name]={'best_params':s.best_params_,'best_cv_f1':float(s.best_score_),'cv_std':float(s.cv_results_['std_test_score'][i]),'best_estimator':s.best_estimator_}
 print(name,summary[name]['best_params'],'mean',summary[name]['best_cv_f1'],'std',summary[name]['cv_std'],'fits',len(s.cv_results_['params'])*5)
import joblib
for n,v in summary.items(): joblib.dump(v['best_estimator'],ROOT/f'outputs/{n}_tuned.joblib')
serial={n:{k:v[k] for k in ('best_params','best_cv_f1','cv_std')} for n,v in summary.items()}
(ROOT/'outputs/tuning_summary.json').write_text(json.dumps(serial,indent=2))
