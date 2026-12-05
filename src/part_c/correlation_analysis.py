import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from revenue_utils import ROOT,REVENUE_FEATURES,dataset
D=dataset();corr=D[REVENUE_FEATURES].corr();print(corr.round(3).to_string());corr.to_csv(ROOT/'outputs/revenue_feature_correlations.csv')
for i,a in enumerate(REVENUE_FEATURES):
 for b in REVENUE_FEATURES[i+1:]:
  v=corr.loc[a,b]
  if abs(v)>.9: print('HIGH CORRELATION',a,b,round(v,3))
