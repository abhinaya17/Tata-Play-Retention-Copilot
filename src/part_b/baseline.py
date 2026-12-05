import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from churn_utils import split_data
from sklearn.metrics import accuracy_score,f1_score
Xtr,Xv,Xte,ytr,yv,yte=split_data();pred=[0]*len(yv)
print("Majority baseline validation accuracy:",accuracy_score(yv,pred));print("Churn-class F1:",f1_score(yv,pred,zero_division=0))
