import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score
from churn_utils import ROOT,split_data,make_preprocessor
Xtr,Xv,Xte,ytr,yv,yte=split_data(); rows=[]
for depth in range(1,11):
 p=Pipeline([('prep',make_preprocessor()),('model',DecisionTreeClassifier(max_depth=depth,random_state=42))]);p.fit(Xtr,ytr)
 rows.append({'max_depth':depth,'training_accuracy':accuracy_score(ytr,p.predict(Xtr)),'validation_churn_f1':f1_score(yv,p.predict(Xv))})
out=pd.DataFrame(rows);out.to_csv(ROOT/'outputs/tree_depth_experiment.csv',index=False);print(out.to_string(index=False))
for name,est in [('Decision tree',DecisionTreeClassifier(random_state=42)),('Random forest',RandomForestClassifier(n_estimators=100,random_state=42))]:
 p=Pipeline([('prep',make_preprocessor()),('model',est)]);p.fit(Xtr,ytr);print(name,'train accuracy',accuracy_score(ytr,p.predict(Xtr)),'validation F1',f1_score(yv,p.predict(Xv)))
