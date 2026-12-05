import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from segment_utils import fit_segments,FEATURES
D,p,mapping,scaler,km=fit_segments();new={'tenure_months':4,'hours_watched_per_week':15,'monthly_recharge_inr':520};z=scaler.transform([[new[c] for c in FEATURES]])[0];dist=np.linalg.norm(km.cluster_centers_-z,axis=1);cid=int(dist.argmin());print('New customer:',new);print('Distances by segment:',{mapping[i]:round(float(dist[i]),4) for i in range(4)});print('Assigned segment:',mapping[cid])
