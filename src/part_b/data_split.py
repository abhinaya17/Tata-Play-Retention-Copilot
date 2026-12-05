import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from churn_utils import split_data, load_data
Xtr,Xv,Xte,ytr,yv,yte=split_data()
print('Split sizes:',len(Xtr),len(Xv),len(Xte))
for name,y in [('train',ytr),('validation',yv),('test',yte)]: print(name, y.value_counts().sort_index().to_dict())
