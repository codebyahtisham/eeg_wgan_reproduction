# eeg_wgan.py: WGAN-GP for EEG, classifiers and all five experiments (run cell by cell)
# %% setup
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, mne
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.linalg import sqrtm
from sklearn.model_selection import train_test_split
dev, L, ITERS, TRIALS = "cuda", 3152, 10000, 10          # paper: 50000 iterations, 100 trials

d = np.load("eegbci_45.npz"); Xo, Xc, ch = d["Xo"], d["Xc"], d["ch"].tolist()
X = np.concatenate([Xo, Xc]); y = np.r_[np.zeros(len(Xo)), np.ones(len(Xc))]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=0)

# %% models: generator and critic following Table S1 (kernel 3, stride 1, padding 0, 150 channels)

cb = lambda: [nn.Conv1d(150, 150, 3), nn.BatchNorm1d(150), nn.LeakyReLU(.2)]

class Up(nn.Module):                                     # Table S1 upsampling: n -> 2n + 2 (52 -> 106)
    def forward(s, x): return F.interpolate(x, size=2 * x.shape[-1] + 2, mode="linear")

class G(nn.Module):
    def __init__(s):
        super().__init__()
        s.fc = nn.Linear(500, 150 * 54)
        s.net = nn.Sequential(*cb(), *[m for _ in range(5) for m in (Up(), *cb(), *cb())],
                              Up(), *cb(), nn.Conv1d(150, 64, 1))        # ends at (64, 3204)
        s.out = nn.Linear(3204, L)
    def forward(s, z): return torch.tanh(s.out(s.net(s.fc(z).view(len(z), 150, 54))))

def Critic(h=150):
    blk = lambda i: [nn.Conv1d(i, h, 3), nn.LeakyReLU(.2), nn.Conv1d(h, h, 3), nn.LeakyReLU(.2), nn.AvgPool1d(2)]
    return nn.Sequential(*blk(64), *[m for _ in range(5) for m in blk(h)],
                         nn.Conv1d(h, 64, 1), nn.Flatten(), nn.Linear(64 * 45, 1))

def init(net):
    for m in net.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)): nn.init.normal_(m.weight, 0, .02)
    return net

# %% WGAN-GP training (cached to disk, so reruns skip training)

def train_wgan(real, iters=ITERS, bs=32, lam=10, nc=5):
    g, c = init(G()).to(dev), init(Critic()).to(dev)
    og = torch.optim.Adam(g.parameters(), 1e-4, betas=(.5, .99))
    oc = torch.optim.Adam(c.parameters(), 1e-4, betas=(.5, .99))
    real = torch.tensor(real).to(dev)
    for it in range(iters):
        for _ in range(nc):
            x = real[torch.randint(len(real), (bs,))]
            f = g(torch.randn(bs, 500, device=dev)).detach()
            e = torch.rand(bs, 1, 1, device=dev)
            xh = (e * x + (1 - e) * f).requires_grad_()
            gr = torch.autograd.grad(c(xh).sum(), xh, create_graph=True)[0]
            gp = ((gr.flatten(1).norm(dim=1) - 1) ** 2).mean()
            loss = c(f).mean() - c(x).mean() + lam * gp
            oc.zero_grad(); loss.backward(); oc.step()
        lg = -c(g(torch.randn(bs, 500, device=dev))).mean()
        og.zero_grad(); lg.backward(); og.step()
        if it % 500 == 0: print(it, round(loss.item(), 3))
    return g.eval()

def get_g(name, real):
    if os.path.exists(f"{name}.pt"):
        g = G().to(dev); g.load_state_dict(torch.load(f"{name}.pt")); return g.eval()
    g = train_wgan(real); torch.save(g.state_dict(), f"{name}.pt"); return g

@torch.no_grad()
def gen(g, n): return g(torch.randn(n, 500, device=dev)).cpu().numpy()

def aug(gs, n):                                          # real train set + n generated samples per class
    if n == 0: return Xtr, ytr
    return np.concatenate([Xtr, *[gen(g, n) for g in gs]]), np.r_[ytr, np.zeros(n), np.ones(n)]

gs = [get_g(f"g_train_{k}", Xtr[ytr == k]) for k in (0, 1)]   # trained on the TRAIN split only

# %% classifiers (CNN, FNN, RNN)

CNN = lambda: nn.Sequential(nn.Conv1d(64, 32, 7, 4), nn.ReLU(), nn.Conv1d(32, 32, 7, 4), nn.ReLU(),
                            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 2))
FNN = lambda: nn.Sequential(nn.AvgPool1d(8), nn.Flatten(), nn.Linear(64 * 394, 128), nn.ReLU(), nn.Linear(128, 2))

class RNN(nn.Module):                                    # GRU over the time axis, pooled 16x to 197 steps
    def __init__(s):
        super().__init__(); s.p = nn.AvgPool1d(16); s.r = nn.GRU(64, 64, batch_first=True); s.o = nn.Linear(64, 2)
    def forward(s, x): return s.o(s.r(s.p(x).transpose(1, 2))[1][0])

def fit(build, Xa, ya, ep=30):
    m = build().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xa, ya = torch.tensor(Xa).to(dev), torch.tensor(ya).long().to(dev)
    for _ in range(ep):
        for i in torch.randperm(len(Xa), device=dev).split(16):
            loss = F.cross_entropy(m(Xa[i]), ya[i]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

@torch.no_grad()
def acc(m): return (m(torch.tensor(Xte).to(dev)).argmax(1).cpu().numpy() == yte).mean()
def trials(build, Xa, ya): return np.array([acc(fit(build, Xa, ya)) for _ in range(TRIALS)])
show = lambda a: f"{a.mean():.3f} ± {a.std():.3f}"

# %% exp 1 + 2: Table 1 (CNN, FNN, RNN), real vs real + 200 generated per class

Xa, ya = aug(gs, 200)
for name, b in [("CNN", CNN), ("FNN", FNN), ("RNN", RNN)]:
    print(f"{name}: real {show(trials(b, Xtr, ytr))} | real + generated {show(trials(b, Xa, ya))}")

# %% exp 3: Table 2 (FID on CNN features)

def feats(m, A):
    with torch.no_grad(): return m[:-1](torch.tensor(A).to(dev)).cpu().numpy()

def fid(a, b):
    (m1, m2), (c1, c2) = (a.mean(0), b.mean(0)), (np.cov(a, rowvar=False), np.cov(b, rowvar=False))
    return ((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * sqrtm(c1 @ c2).real)

noise = np.random.uniform(-1, 1, (200, 64, L)).astype("float32")
R = np.zeros((TRIALS, 2, 2))                             # trial, class, [noise, generated]
for t in range(TRIALS):
    m = fit(CNN, Xtr, ytr)
    for k in (0, 1):
        fr = feats(m, Xtr[ytr == k])
        R[t, k] = fid(fr, feats(m, noise)), fid(fr, feats(m, gen(gs[k], 200)))
for k, name in enumerate(["Eyes open", "Eyes closed"]):
    print(f"{name}: real vs real 0.0 | real vs noise {R[:, k, 0].mean():.3f} | real vs generated {R[:, k, 1].mean():.3f}")

# %% exp 4a: PSD, real vs generated (Fig 1; Welch, Hann 256, 50% overlap)

names = ["Eyes open", "Eyes closed"]
real_k = [Xtr[ytr == k] for k in (0, 1)]; gen_k = [gen(g, 36) for g in gs]
def psd(A):
    f, p = welch(A, fs=160, window="hann", nperseg=256, axis=-1); return f, p.mean(0)   # p: (64, freq)
for k in (0, 1):
    plt.figure(); plt.title(names[k])
    for A, c, lab in [(real_k[k], "r", "Real"), (gen_k[k], "b", "Generated")]:
        f, p = psd(A); plt.plot(f, 10 * np.log10(p.mean(0)), c, label=lab)
    plt.xlabel("Hz"); plt.ylabel("dB"); plt.legend(); plt.show()

# %% exp 4b: normalized topographic band-power maps (Figs 2-3)

bands = {"Delta (0-4 Hz)": (0, 4), "Theta (4-8 Hz)": (4, 8), "Alpha (8-12 Hz)": (8, 12),
         "Beta (12-30 Hz)": (12, 30), "Gamma (30-45 Hz)": (30, 45)}
info = mne.create_info(ch, 160, "eeg"); info.set_montage("standard_1005")
for k in (0, 1):
    fig, ax = plt.subplots(2, 5, figsize=(14, 6)); fig.suptitle(names[k])
    for r, (A, lab) in enumerate([(real_k[k], "Real"), (gen_k[k], "Generated")]):
        f, p = psd(A)
        for c, (b, (lo, hi)) in enumerate(bands.items()):
            v = p[:, (f >= lo) & (f < hi)].mean(1)
            mne.viz.plot_topomap(v / v.max(), info, axes=ax[r, c], cmap="Reds", vlim=(0, 1), show=False)
            ax[r, c].set_title(f"{lab}\n{b}", fontsize=9)
    plt.show()

# %% exp 5a: number of generated samples per class (CNN)

for n in (0, 100, 200, 400):
    print(f"n = {n}: {show(trials(CNN, *aug(gs, n)))}")

# %% exp 5b: leakage check, GAN trained on train split only vs on ALL data (incl. test recordings)

ga = [get_g(f"g_all_{k}", X[y == k]) for k in (0, 1)]
for name, g in [("GAN on train split", gs), ("GAN on all data", ga)]:
    print(f"{name}: {show(trials(CNN, *aug(g, 200)))}")
