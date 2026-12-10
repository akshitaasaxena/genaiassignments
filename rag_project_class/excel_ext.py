from pathlib import Path
import pandas as pd

path = Path(__file__).resolve().parent / "sample pdf" / "DSA_Tree_Tracker.xlsx"
df = pd.read_excel(path)
print(df)

sheets = pd.read_excel(path, sheet_name=None)
print(list(sheets.keys()))