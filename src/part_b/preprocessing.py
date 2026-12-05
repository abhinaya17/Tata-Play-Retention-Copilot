import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import pandas as pd
from churn_utils import ROOT,split_data,make_preprocessor
Xtr,Xv,Xte,ytr,yv,yte=split_data();prep=make_preprocessor();a=prep.fit_transform(Xtr);b=prep.transform(Xv);c=prep.transform(Xte)
print("Split sizes",a.shape,b.shape,c.shape);print("Output features",len(prep.get_feature_names_out()));print("Missing after transform",pd.isna(a).sum(),pd.isna(b).sum(),pd.isna(c).sum());print("Median age",prep.named_transformers_["num"].named_steps["imputer"].statistics_[1]);print("Scaler mean tenure",prep.named_transformers_["num"].named_steps["scaler"].mean_[0])
