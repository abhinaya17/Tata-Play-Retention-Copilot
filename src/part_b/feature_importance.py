import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import joblib,pandas as pd
from churn_utils import ROOT
m=joblib.load(ROOT/"outputs/random_forest_tuned.joblib");prep=m.named_steps["prep"];est=m.named_steps["model"];names=prep.get_feature_names_out();out=pd.DataFrame({"feature":names,"importance":est.feature_importances_}).sort_values("importance",ascending=False);out.to_csv(ROOT/"outputs/feature_importance.csv",index=False);print(out.head(15).to_string(index=False))
