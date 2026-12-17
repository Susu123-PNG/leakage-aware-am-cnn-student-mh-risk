
import numpy as np, pandas as pd, torch, torch.nn as nn, sys
WORK = "/mnt/agents/output/raw_rerun"

def conv_bn(k, cin, cout):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU())
class SE(nn.Module):
    def __init__(self, m, r=4):
        super().__init__()
        self.fc1 = nn.Linear(m, max(1, m // r)); self.fc2 = nn.Linear(max(1, m // r), m)
    def forward(self, x):
        return x * torch.sigmoid(self.fc2(torch.relu(self.fc1(x.mean(dim=2))))).unsqueeze(-1)
class MultiScaleCNN(nn.Module):
    def __init__(self, channels=(40,40,40), kernels=(2,3,5), se=True):
        super().__init__()
        self.branches = nn.ModuleList([conv_bn(k, 1, c) for k, c in zip(kernels, channels)])
        self.se = SE(sum(channels)) if se else nn.Identity()
        self.head = nn.Linear(sum(channels), 2)
    def forward(self, x):
        x = x.unsqueeze(1); L = x.shape[-1]
        outs = [b(x)[..., :L] for b in self.branches]
        return self.head(self.se(torch.cat(outs, dim=1)).mean(dim=2))
class StandardCNN(nn.Module):
    def __init__(self, ch=24, k=3):
        super().__init__()
        self.c = nn.Sequential(conv_bn(k, 1, ch), conv_bn(k, ch, ch)); self.head = nn.Linear(ch, 2)
    def forward(self, x): return self.head(self.c(x.unsqueeze(1)).mean(dim=2))
class TinyTransformer(nn.Module):
    def __init__(self, d=32, heads=4):
        super().__init__()
        self.proj = nn.Linear(1, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 64, batch_first=True), 1)
        self.head = nn.Linear(d, 2)
    def forward(self, x): return self.head(self.enc(self.proj(x.unsqueeze(-1))).mean(dim=1))
def build(name):
    return {"AM-CNN": MultiScaleCNN((40,40,40),(2,3,5),True), "PM-CNN": MultiScaleCNN((36,36,36),(3,3,3),True),
            "CNN": StandardCNN(), "Transformer": TinyTransformer()}[name]

def train_torch(model_name, Xtr, ytr, seed=0, patience=10):
    torch.manual_seed(seed); np.random.seed(seed)
    idx = np.arange(len(ytr)); rng = np.random.default_rng(seed); val_mask = np.zeros(len(ytr), bool)
    for cls in (0,1):
        ci = idx[ytr==cls]; rng.shuffle(ci); val_mask[ci[:max(1,int(0.1*len(ci)))]] = True
    Xtr_t = torch.tensor(Xtr[~val_mask]); ytr_t = torch.tensor(ytr[~val_mask])
    Xva_t = torch.tensor(Xtr[val_mask]); yva_t = torch.tensor(ytr[val_mask])
    model = build(model_name)
    opt = torch.optim.Adam(model.parameters(), lr=0.001); lossf = nn.CrossEntropyLoss()
    best, best_state, wait = 1e9, None, 0
    for ep in range(100):
        model.train(); perm = torch.randperm(len(ytr_t))
        for i in range(0, len(ytr_t), 32):
            b = perm[i:i+32]; opt.zero_grad()
            loss = lossf(model(Xtr_t[b]), ytr_t[b]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): v = lossf(model(Xva_t), yva_t).item()
        if v < best - 1e4 * -1e-8 if False else v < best - 1e-4:
            best, best_state, wait = v, {k:t.clone() for k,t in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state); model.eval()
    return model

torch.set_num_threads(2)
name = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else 'main'
df = pd.read_csv(WORK + '/data/' + ('main' if label == 'main_group' else label) + '.csv')
yv = df['y'].values; Xv = df.drop(columns=['y']).values.astype(np.float32)
P = np.zeros((len(yv), 50))
for rep in range(10):
    sp = pd.read_csv(WORK + '/splits/' + label + '/rep' + str(rep) + '.csv')
    for f in range(5):
        te = sp['fold'].values == f; tr = ~te
        model = train_torch(name, Xv[tr], yv[tr], seed=rep*10+f)
        with torch.no_grad():
            P[te, rep*5+f] = torch.softmax(model(torch.tensor(Xv[te])),1)[:,1].numpy()
    print(name, 'rep', rep, 'done', flush=True)
np.save(WORK + '/results/pred_' + name + '_' + label + '.npy', P)
print(name, label, 'ALL DONE', flush=True)
