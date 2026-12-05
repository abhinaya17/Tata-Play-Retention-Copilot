import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from segment_utils import ROOT,fit_segments
D,p,mapping,_,_=fit_segments();p['segment_name']=p.segment_id.map(mapping);p['churn_rate_pct']=p.pop('churn_rate')*100;p.to_csv(ROOT/'outputs/cluster_profiles.csv',index=False);print(p.round(2).to_string(index=False))
