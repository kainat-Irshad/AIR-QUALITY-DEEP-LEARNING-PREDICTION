import numpy as np
import pytest

torch = pytest.importorskip("torch")
from app.numpy_model import NumpyLSTM
from src.data.config import ROOT
from src.model import load_checkpoint


def test_numpy_matches_pytorch():
    x = np.random.default_rng(0).normal(size=(5, 24, 16)).astype("float32")
    model, _ = load_checkpoint(ROOT / "checkpoints" / "selected.pt")
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    got = NumpyLSTM(ROOT / "checkpoints" / "selected_weights.npz")(x)
    assert np.allclose(got, expected, atol=1e-4)
