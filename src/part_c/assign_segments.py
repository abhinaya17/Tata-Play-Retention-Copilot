import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from segment_utils import ROOT,fit_segments
D,p,mapping,_,_=fit_segments();out=D[['subscriber_id','segment_id']].copy();out['segment_name']=out.segment_id.map(mapping);out.to_csv(ROOT/'outputs/segments.csv',index=False);print(out.segment_name.value_counts().to_string())
