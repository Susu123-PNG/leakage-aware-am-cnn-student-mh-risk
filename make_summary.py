
import numpy as np, pandas as pd, os
from scipy import stats as st
WORK = "/mnt/agents/output/raw_rerun"
df = pd.read_csv(WORK + '/data/main.csv'); y = df['y'].values
n_train = int(np.floor(0.8*len(y)))

def perfold_f1(P):
    f1s=[]
    for c in range(P.shape[1]):
        m = P[:,c]!=0
        pred=(P[m,c]>=0.5).astype(int); yy=y[m]
        tp=((pred==1)&(yy==1)).sum(); fp=((pred==1)&(yy==0)).sum(); fn=((pred==0)&(yy==1)).sum()
        p=tp/max(tp+fp,1); r=tp/max(tp+fn,1); f1s.append(2*p*r/max(p+r,1e-9))
    return np.array(f1s)

def agg_pred(P):
    a=np.full(P.shape,np.nan)
    for c in range(P.shape[1]):
        m=P[:,c]!=0; a[m,c]=P[m,c]
    return (np.nanmean(a,axis=1)>=0.5).astype(int)

def summary_row(name, label='main'):
    path = WORK+'/results/pred_'+name+'_'+label+'.npy'
    if not os.path.exists(path): return None
    P = np.load(path)
    ap = agg_pred(P)
    tp=((ap==1)&(y==1)).sum(); fp=((ap==1)&(y==0)).sum(); fn=((ap==0)&(y==1)).sum(); tn=((ap==0)&(y==0)).sum()
    p=tp/max(tp+fp,1); r=tp/max(tp+fn,1); f1=2*p*r/max(p+r,1e-9)
    pf = perfold_f1(P)
    return dict(model=name,label=label,F1=round(f1,4),ACC=round((tp+tn)/len(y),4),
                P=round(p,4),R=round(r,4),AUC='',foldF1_mean=round(pf.mean(),4),
                foldF1_sd=round(pf.std(),4),TP=tp,FP=fp,FN=fn,TN=tn)

def auc_agg(P):
    ap_prob = []
    a=np.full(P.shape,np.nan)
    for c in range(P.shape[1]):
        m=P[:,c]!=0; a[m,c]=P[m,c]
    return np.nanmean(a,axis=1)

def mcnemar(P1,P2):
    p1,p2 = agg_pred(P1), agg_pred(P2)
    b=int(((p1==1)&(p2==0)&(y==1)).sum()); c=int(((p1==0)&(p2==1)&(y==1)).sum())
    n=b+c
    pval = st.chi2.sf((abs(b-c)-1)**2/n,1) if n>0 else 1.0
    return pval,b,c

def nb(P1,P2):
    d = perfold_f1(P1)-perfold_f1(P2)
    t = d.mean()/np.sqrt((1/len(d)+n_train/len(y))*d.var(ddof=1))
    return t, 2*st.t.sf(abs(t),len(d)-1), d.mean()

out=[]
# 主标签所有可用模型
for m in ['AM-CNN','PM-CNN','CNN','Transformer','LR','RF','LGBM','MLP']:
    r = summary_row(m,'main')
    if r: out.append(r)
main_df = pd.DataFrame(out)

# 关键对比: AM-CNN vs LGBM(替代XGBoost) 与 vs PM-CNN
lines=[]
pa = WORK+'/results/pred_AM-CNN_main.npy'
if os.path.exists(pa):
    PA = np.load(pa)
    for other in ['LGBM','PM-CNN','RF']:
        po = WORK+f'/results/pred_{other}_main.npy'
        if os.path.exists(po):
            PO=np.load(po)
            pv,bb,cc = mcnemar(PA,PO)
            t,npv,diff = nb(PA,PO)
            lines.append(f'AM-CNN vs {other}: McNemar p={pv:.4f} (b={bb},c={cc}); Nadeau-Bengio t={t:.2f} p={npv:.4f} dF1={diff:.4f}')

# 替代标签表
alt=[]
for L in ['severe','dep','anx','str']:
    for m in ['AM-CNN','LGBM']:
        r = summary_row(m,L)
        if r: alt.append(r)
alt_df = pd.DataFrame(alt)

# group-aware
ga=[]
for m in ['AM-CNN','LGBM']:
    r = summary_row(m,'main_group')
    if r: ga.append(r)
ga_df = pd.DataFrame(ga)

with open(WORK+'/SUMMARY.txt','w') as f:
    f.write('=== 原始1977条 - 主标签 (Medium+Severe) 样本级聚合指标 ===\n')
    f.write(main_df.to_string(index=False) if len(main_df) else '(无)\n')
    f.write('\n\n=== 关键统计检验 ===\n'+'\n'.join(lines))
    f.write('\n\n=== 替代标签 (原始数据) ===\n')
    f.write(alt_df.to_string(index=False) if len(alt_df) else '(无)\n')
    f.write('\n\n=== Group-aware CV (原始数据) ===\n')
    f.write(ga_df.to_string(index=False) if len(ga_df) else '(无)\n')
print('SUMMARY written')
