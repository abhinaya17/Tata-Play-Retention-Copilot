import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from churn_utils import split_data,make_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
Xtr,Xv,Xte,ytr,yv,yte=split_data()
for name,est in [("Logistic Regression",LogisticRegression(max_iter=1000)),("Decision Tree",DecisionTreeClassifier(random_state=42))]:
 p=Pipeline([("prep",make_preprocessor()),("model",est)]);p.fit(Xtr,ytr);pred=p.predict(Xv);print(name,{"accuracy":accuracy_score(yv,pred),"precision":precision_score(yv,pred,zero_division=0),"recall":recall_score(yv,pred,zero_division=0),"f1":f1_score(yv,pred,zero_division=0)})
