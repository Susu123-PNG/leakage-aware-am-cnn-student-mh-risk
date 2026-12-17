"""Data preparation for the original 1,977-record version (Section 4.1.1).
Reconstructs the composite label and writes one-hot features (48 dims)."""
import pandas as pd, numpy as np, os

RAW = "Raw Data.csv"   # original 1,977 x 39 CSV from figshare/Mendeley
OUT = "data"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(RAW)
assert df.shape[0] == 1977 and df.shape[1] == 39
pred7 = list(df.columns[:7])
X = pd.get_dummies(df[pred7], columns=pred7).astype(float)
X = X[sorted(X.columns)]
assert X.shape[1] == 48, X.shape

total = df["Anxiety Value"] + df["Stress Value"] + df["Depression Value"]
level = pd.cut(total, [-1, 41, 61, 999], labels=["Low", "Medium", "Severe"])

labels = {
    "main":   (level != "Low").astype(int),
    "severe": (level == "Severe").astype(int),
    "dep":    (df["Depression Value"] >= 15).astype(int),
    "anx":    (df["Anxiety Value"] >= 12).astype(int),
    "str":    (df["Stress Value"] >= 22).astype(int),
}
for k, y in labels.items():
    pd.concat([y.rename("y"), X.reset_index(drop=True)], axis=1
              ).to_csv(f"{OUT}/{k}.csv", index=False)
    print(k, "pos rate %.4f" % y.mean())
print("done")
