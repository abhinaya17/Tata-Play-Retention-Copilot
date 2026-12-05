import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from churn_utils import split_data,make_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
Xtr,Xv,Xte,ytr,yv,yte=split_data();p=Pipeline([("prep",make_preprocessor()),("model",RandomForestClassifier(n_estimators=100,random_state=42))]);p.fit(Xtr,ytr);pred=p.predict(Xv);print("train accuracy",accuracy_score(ytr,p.predict(Xtr)));print("validation",accuracy_score(yv,pred),precision_score(yv,pred,zero_division=0),recall_score(yv,pred,zero_division=0),f1_score(yv,pred,zero_division=0))
