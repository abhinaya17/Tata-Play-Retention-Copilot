import sys,json,joblib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,Lasso
from sklearn.model_selection import GridSearchCV,KFold
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from revenue_utils import ROOT,REVENUE_FEATURES,split
D,Xtr,Xte,ytr,yte=split();cv=KFold(n_splits=5,shuffle=True,random_state=42);summary={}
for name,est in [('ridge',Ridge()),('lasso',Lasso(max_iter=20000))]:
 p=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),('model',est)]);s=GridSearchCV(p,{'model__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]},scoring='r2',cv=cv,n_jobs=-1);s.fit(Xtr,ytr);best=s.best_estimator_;pred=best.predict(Xte);summary[name]={'best_alpha':s.best_params_['model__alpha'],'cv_r2':s.best_score_,'test_r2':r2_score(yte,pred),'mae':mean_absolute_error(yte,pred),'rmse':mean_squared_error(yte,pred)**.5};joblib.dump(best,ROOT/f'outputs/{name}_revenue.joblib');print(name,summary[name])
 if name=='lasso':
  co=best.named_steps['model'].coef_;print('Lasso coefficients',dict(zip(REVENUE_FEATURES,co)));print('Zero coefficients',[f for f,c in zip(REVENUE_FEATURES,co) if abs(c)<1e-8])
(ROOT/'outputs/revenue_model_summary.json').write_text(json.dumps(summary,indent=2))
