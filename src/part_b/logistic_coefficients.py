import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from churn_utils import ROOT,split_data,make_preprocessor
Xtr,Xv,Xte,ytr,yv,yte=split_data();p=Pipeline([("prep",make_preprocessor()),("model",LogisticRegression(C=100,max_iter=2000))]);p.fit(Xtr,ytr);out=pd.DataFrame({"feature":p.named_steps["prep"].get_feature_names_out(),"coefficient":p.named_steps["model"].coef_[0]});out["direction"]=out.coefficient.map(lambda x:"positive" if x>0 else "negative");out["abs_coefficient"]=out.coefficient.abs();out.sort_values("abs_coefficient",ascending=False).to_csv(ROOT/"outputs/logistic_coefficients.csv",index=False);print(out.sort_values("abs_coefficient",ascending=False).head(15).to_string(index=False))
