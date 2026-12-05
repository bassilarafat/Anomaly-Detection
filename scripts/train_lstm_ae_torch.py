"""LSTM autoencoder challenger (PyTorch).

STATUS: written but NOT executed. PyTorch was not installed in the environment where the
project was built. Treat it as a starting point and check it before relying on it.

Design (same protocol as the other models):
  * per-machine z-scaling fitted on normal training rows only
  * training windows of 10 minutes that contain only normal readings
  * score = reconstruction error of the NEWEST time step (whole-window error was shown to fail:
    a spike stays in the next nine windows)
  * threshold = 99th percentile of scores on held-out normal validation readings (label-free)
Run: python scripts/train_lstm_ae_torch.py
"""
import pathlib
import sys

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anomaly.data import SENSORS, MachineScaler, load, time_split  # noqa: E402
from anomaly.features import clean_history  # noqa: E402
from anomaly.metrics import point_metrics  # noqa: E402

W = 10
torch.manual_seed(42)
np.random.seed(42)


class LSTMAE(nn.Module):
    def __init__(self, n_features=4, hidden=16, latent=8):
        super().__init__()
        self.enc = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = self.to_latent(h[-1])
        d = self.from_latent(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(d)
        return self.out(y)


def windows(Z, machines, w=W):
    X, idx = [], []
    for i in range(len(Z)):
        lo = i - w + 1
        if lo < 0 or machines[lo] != machines[i]:
            continue
        X.append(Z[lo:i + 1])
        idx.append(i)
    return np.asarray(X, dtype=np.float32), np.asarray(idx)


def main():
    df = time_split(load(str(ROOT / "data" / "predictive_maintenance_dataset.csv")))
    tr = (df.split == "train").values
    sc = MachineScaler(SENSORS).fit(df[tr & (df.label == 0).values])
    Z = sc.transform(df)
    m = df.machine_id.values
    y = df.label.values

    X, idx = windows(Z, m)
    clean = clean_history(y, m, W)
    train_sel = tr[idx] & clean[idx]
    Xtr = torch.tensor(X[train_sel])

    model = LSTMAE()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(200):
        opt.zero_grad()
        loss = ((model(Xtr) - Xtr) ** 2).mean()
        loss.backward()
        opt.step()
    print("final train loss", float(loss))

    model.eval()
    with torch.no_grad():
        Xa = torch.tensor(X)
        err = ((model(Xa) - Xa) ** 2)[:, -1, :].sum(dim=1).numpy()  # newest step only

    val = (df.split == "val").values[idx]
    test = (df.split == "test").values[idx]
    val_normal = val & (y[idx] == 0) & clean[idx]
    thr = np.percentile(err[val_normal], 99)
    pred = err[test] > thr
    print("threshold", thr)
    print(point_metrics(y[idx][test], pred))


if __name__ == "__main__":
    main()
