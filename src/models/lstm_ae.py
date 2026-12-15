"""Deep learning model: LSTM autoencoder (PyTorch).

The autoencoder reads the last SEQ_LEN seconds of the 8 calibrated sensors,
squeezes them into a small latent vector and tries to rebuild the same
window. Trained only on normal data, it learns to rebuild normal patterns
well. When a fault changes how the sensors move together, the rebuild gets
worse, and the reconstruction error becomes the anomaly score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import config


class _LSTMAE(nn.Module):
    def __init__(self, n_features: int, hidden: int, latent: int):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)                     # h: (1, batch, hidden)
        z = self.to_latent(h[-1])                       # (batch, latent)
        rep = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder(rep)
        return self.output(out)


def _windows(values: np.ndarray, seq_len: int) -> np.ndarray:
    """All windows ending at every row. The start is padded with the first row
    so that every row gets a score."""
    pad = np.repeat(values[:1], seq_len - 1, axis=0)
    v = np.vstack([pad, values])
    idx = np.arange(seq_len)[None, :] + np.arange(len(values))[:, None]
    return v[idx].astype(np.float32)


class LSTMAutoencoderDetector:
    name = "LSTM Autoencoder"
    file_name = "lstm_ae.pt"

    def __init__(self, seq_len: int = config.SEQ_LEN):
        self.seq_len = seq_len
        torch.manual_seed(config.RANDOM_STATE)  # same starting weights every run
        self.net = _LSTMAE(len(config.SENSORS), config.LSTM_HIDDEN, config.LSTM_LATENT)
        self.history: list[float] = []

    def fit(self, train_frames: list[pd.DataFrame], verbose: bool = True) -> "LSTMAutoencoderDetector":
        # One thread + fixed seed makes training repeatable: multi-threaded
        # CPU maths can add numbers in a different order on each run.
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(config.RANDOM_STATE)
        X = np.concatenate([_windows(f[config.SENSORS].to_numpy(), self.seq_len) for f in train_frames])
        data = torch.from_numpy(X)
        opt = torch.optim.Adam(self.net.parameters(), lr=config.LSTM_LR)
        loss_fn = nn.MSELoss()
        self.net.train()
        for epoch in range(config.LSTM_EPOCHS):
            perm = torch.randperm(len(data))
            total = 0.0
            for i in range(0, len(data), config.LSTM_BATCH):
                batch = data[perm[i:i + config.LSTM_BATCH]]
                opt.zero_grad()
                loss = loss_fn(self.net(batch), batch)
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            self.history.append(total / len(data))
            if verbose:
                print(f"  epoch {epoch + 1:2d}/{config.LSTM_EPOCHS}  loss {self.history[-1]:.4f}")
        torch.set_num_threads(threads)
        return self

    @torch.no_grad()
    def _errors(self, scaled: pd.DataFrame) -> np.ndarray:
        """Squared reconstruction error per row and sensor, averaged over the window."""
        self.net.eval()
        X = torch.from_numpy(_windows(scaled[config.SENSORS].to_numpy(), self.seq_len))
        recon = torch.cat([self.net(X[i:i + 2048]) for i in range(0, len(X), 2048)])
        return ((recon - X) ** 2).mean(dim=1).numpy()   # (rows, sensors)

    def score(self, scaled: pd.DataFrame) -> np.ndarray:
        return self._errors(scaled).mean(axis=1)

    def contributions(self, scaled: pd.DataFrame) -> pd.DataFrame:
        e = pd.DataFrame(self._errors(scaled), columns=config.SENSORS, index=scaled.index)
        return e.div(e.sum(axis=1) + 1e-9, axis=0)

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "seq_len": self.seq_len, "history": self.history}, path)

    @classmethod
    def load(cls, path) -> "LSTMAutoencoderDetector":
        d = torch.load(path, weights_only=False)
        obj = cls(seq_len=d["seq_len"])
        obj.net.load_state_dict(d["state"])
        obj.history = d["history"]
        return obj
