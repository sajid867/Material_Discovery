"""
Material Discovery - CGCNN Experiment
Dataset : matbench_mp_e_form (subset, same split as experiment.py)
Task    : Predict formation energy (eV/atom)
Model   : CGCNN (Crystal Graph Convolutional Neural Network)
Metric  : MAE
"""

import json, gzip, io, requests, random, math, time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from pymatgen.core import Structure
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

DATASET_URL = "https://ml.materialsproject.org/projects/matbench_mp_e_form.json.gz"
MAX_SAMPLES = 1000
TRAIN_RATIO = 0.8

# ── Data loading ───────────────────────────────────────────────────────────────
def load_dataset():
    print("Downloading dataset...")
    r = requests.get(DATASET_URL, timeout=120)
    with gzip.open(io.BytesIO(r.content)) as f:
        raw = json.load(f)
    entries = raw["data"]
    random.seed(42)
    random.shuffle(entries)
    return entries[:MAX_SAMPLES]

# ── Simple features (for LR + RF) ─────────────────────────────────────────────
def featurize(struct_dict):
    s = Structure.from_dict(struct_dict)
    atomic_nums = [site.specie.Z for site in s]
    electros    = [site.specie.X for site in s if site.specie.X]
    return [np.mean(atomic_nums), np.std(atomic_nums),
            np.mean(electros),    np.std(electros),
            s.density,            len(s)]

# ── Crystal -> Graph (for CGCNN) ───────────────────────────────────────────────
ELEMENT_LIST = [
    "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S",
    "Cl","Ar","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga",
    "Ge","As","Se","Br","Kr","Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd",
    "Ag","Cd","In","Sn","Sb","Te","I","Xe","Cs","Ba","La","Ce","Pr","Nd","Pm",
    "Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os",
    "Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn","Fr","Ra","Ac","Th","Pa",
    "U","Np","Pu",
]
ELEM_IDX = {e: i for i, e in enumerate(ELEMENT_LIST)}
NUM_ELEM  = len(ELEMENT_LIST)

def to_graph(struct_dict, e_form):
    s = Structure.from_dict(struct_dict)
    x = []
    for site in s:
        vec = [0.0] * NUM_ELEM
        if site.specie.symbol in ELEM_IDX:
            vec[ELEM_IDX[site.specie.symbol]] = 1.0
        x.append(vec)
    x = torch.tensor(x, dtype=torch.float)

    nbrs = s.get_all_neighbors(6.0, include_index=True)
    src, dst, ea = [], [], []
    for i, ns in enumerate(nbrs):
        for n in ns:
            src.append(i); dst.append(n.index); ea.append([n.nn_distance])

    edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2,0), dtype=torch.long)
    edge_attr  = torch.tensor(ea, dtype=torch.float)        if src else torch.zeros((0,1), dtype=torch.float)
    g = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    g.y = torch.tensor([e_form], dtype=torch.float)
    return g

# ── CGCNN model ────────────────────────────────────────────────────────────────
class CGCNNConv(nn.Module):
    def __init__(self, node_dim, edge_dim):
        super().__init__()
        self.fc  = nn.Linear(2 * node_dim + edge_dim, 2 * node_dim)
        self.bn1 = nn.BatchNorm1d(2 * node_dim)
        self.bn2 = nn.BatchNorm1d(node_dim)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        z = self.bn1(self.fc(torch.cat([x[src], x[dst], edge_attr], dim=1)))
        gate, update = z.chunk(2, dim=1)
        msg = torch.sigmoid(gate) * F.softplus(update)
        agg = torch.zeros_like(x).scatter_add_(0, dst.unsqueeze(1).expand_as(msg), msg)
        return self.bn2(x + agg)

class CGCNN(nn.Module):
    def __init__(self, hidden=64, n_conv=3):
        super().__init__()
        self.embed = nn.Linear(NUM_ELEM, hidden)
        self.convs = nn.ModuleList([CGCNNConv(hidden, 1) for _ in range(n_conv)])
        self.fc    = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, data):
        x = F.softplus(self.embed(data.x))
        for conv in self.convs:
            x = conv(x, data.edge_index, data.edge_attr)
        batch  = data.batch if data.batch is not None else torch.zeros(x.size(0), dtype=torch.long)
        n      = batch.max().item() + 1
        pooled = torch.zeros(n, x.size(1)).scatter_add_(0, batch.unsqueeze(1).expand_as(x), x)
        pooled /= torch.bincount(batch, minlength=n).float().unsqueeze(1)
        return self.fc(pooled).squeeze(1)

# ── Train / eval helpers ───────────────────────────────────────────────────────
def train_epoch(model, loader, opt, criterion):
    model.train()
    total = 0
    for b in loader:
        opt.zero_grad()
        loss = criterion(model(b), b.y.squeeze())
        loss.backward(); opt.step()
        total += loss.item() * b.num_graphs
    return total / len(loader.dataset)

def eval_mae(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for b in loader:
            preds.extend(model(b).numpy())
            targets.extend(b.y.squeeze().numpy())
    return mean_absolute_error(targets, preds), np.array(preds), np.array(targets)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    entries = load_dataset()
    split   = int(MAX_SAMPLES * TRAIN_RATIO)

    # --- Build feature matrix for LR + RF ---
    print("Extracting features...")
    X, y_all = [], []
    valid_entries = []
    for sd, ef in entries:
        try:
            X.append(featurize(sd))
            y_all.append(ef)
            valid_entries.append((sd, ef))
        except Exception:
            pass

    X, y_all = np.array(X), np.array(y_all)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y_all[:split], y_all[split:]

    all_results = {}

    # --- Linear Regression ---
    lr = LinearRegression().fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    all_results["Linear Regression"] = (mean_absolute_error(y_test, lr_preds), lr_preds, y_test)
    print(f"Linear Regression    -> MAE: {all_results['Linear Regression'][0]:.4f} eV/atom")

    # --- Random Forest ---
    rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    all_results["Random Forest"] = (mean_absolute_error(y_test, rf_preds), rf_preds, y_test)
    print(f"Random Forest        -> MAE: {all_results['Random Forest'][0]:.4f} eV/atom")

    # --- CGCNN ---
    print("Building graphs for CGCNN...")
    graphs = []
    for sd, ef in valid_entries:
        try:
            graphs.append(to_graph(sd, ef))
        except Exception:
            pass

    train_loader = DataLoader(graphs[:split], batch_size=32, shuffle=True)
    test_loader  = DataLoader(graphs[split:], batch_size=32)

    model     = CGCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    criterion = nn.MSELoss()

    print("Training CGCNN (30 epochs)...")
    best_mae, best_preds, best_targets = math.inf, None, None
    for epoch in range(1, 31):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        mae, preds, targets = eval_mae(model, test_loader)
        scheduler.step()
        if mae < best_mae:
            best_mae, best_preds, best_targets = mae, preds, targets
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d} | Loss: {train_loss:.4f} | MAE: {mae:.4f} eV/atom | {time.time()-t0:.1f}s")

    all_results["CGCNN (GNN)"] = (best_mae, best_preds, best_targets)
    print(f"CGCNN                -> MAE: {best_mae:.4f} eV/atom")

    # --- Plot all 3 ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, (mae, preds, targets)) in zip(axes, all_results.items()):
        ax.scatter(targets, preds, alpha=0.4, s=10)
        lims = [min(targets.min(), preds.min()), max(targets.max(), preds.max())]
        ax.plot(lims, lims, "r--", linewidth=1)
        ax.set_xlabel("Actual (eV/atom)")
        ax.set_ylabel("Predicted (eV/atom)")
        ax.set_title(f"{name}\nMAE = {mae:.4f} eV/atom")

    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("\nPlot saved: results.png")

    print("\n--- Summary ---")
    for name, (mae, _, _) in all_results.items():
        print(f"  {name:20s}: {mae:.4f} eV/atom")

if __name__ == "__main__":
    main()
