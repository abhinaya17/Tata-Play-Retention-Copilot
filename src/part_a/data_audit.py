from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
for name in ["subscribers","recharges","plans","tickets"]:
 df=pd.read_csv(ROOT/f"data/raw/{name}.csv")
 print(f"\n=== {name.upper()} AUDIT ===")
 print("shape:",df.shape)
 print("column | dtype | missing | missing_pct | distinct")
 for col in df.columns:
  missing=int(df[col].isna().sum()); print(f"{col} | {df[col].dtype} | {missing} | {missing/len(df)*100:.2f}% | {df[col].nunique(dropna=True)}")
 print("exact duplicate rows:",int(df.duplicated().sum()))
