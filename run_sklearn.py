
import numpy as np, pandas as pd, lightgbm as lgb, sys
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
WORK = "/mnt/agents/output/raw_rerun"
model_name, label = sys.argv[1], sys.argv[2]
df = pd.read_csv(WORK + '/data/' + ('main' if label=='main_group' else label) + '.csv')
yv = df['y'].values; Xv = df.drop(columns=['y']).values.astype(np.float32)
def train(name, Xtr, ytr, seed):
    if name=='LR': return LogisticRegression(max_iter=2000).fit(Xtr,ytr)
    if name=='LGBM': return lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,max_depth=5,random_state=seed,verbose=-1).fit(Xtr,ytr)
    if name=='RF': return RandomForestClassifier(n_estimators=300,max_depth=5,random_state=seed).fit(Xtr,ytr)
P = np.zeros((len(yv), 50))
for rep in range(10):
    sp = pd.read_csv(WORK + '/splits/' + label + '/rep' + str(rep) + '.csv')
    for f in range(5):
        te = sp['fold'].values == f; tr = ~te
        m = train(model_name, Xv[tr], yv[tr], rep*10+f)
        P[te, rep*5+f] = m.predict_proba(Xv[te])[:,1]
np.save(WORK + '/results/pred_' + model_name + '_' + label + '.npy', P)
print(model_name, label, 'ALL DONE', flush=True)
