"""The trained LSTM, run with numpy only (no PyTorch), so the app stays small."""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class NumpyLSTM:
    def __init__(self, path):
        w = np.load(path)
        self.layers = [(w[f"w_ih_{i}"], w[f"w_hh_{i}"], w[f"b_ih_{i}"] + w[f"b_hh_{i}"])
                       for i in range(int(w["num_layers"]))]
        self.head_w, self.head_b = w["head_w"], w["head_b"]
        self.hidden_size = int(w["hidden_size"])

    def __call__(self, x):
        """x: (batch, time, features) -> (batch, 1), same as PM25LSTM.forward."""
        seq = np.asarray(x, dtype=np.float32)
        for w_ih, w_hh, b in self.layers:
            h = np.zeros((seq.shape[0], self.hidden_size), np.float32)
            c = np.zeros_like(h)
            out = []
            for t in range(seq.shape[1]):
                z = seq[:, t] @ w_ih.T + h @ w_hh.T + b
                i, f, g, o = np.split(z, 4, axis=1)   # PyTorch gate order
                c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
                h = sigmoid(o) * np.tanh(c)
                out.append(h)
            seq = np.stack(out, axis=1)
        return seq[:, -1] @ self.head_w.T + self.head_b
