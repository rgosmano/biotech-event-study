"""Quick checks for the learned null (src/diffusion_null.py). Skipped if PyTorch is missing.

    python -m pytest tests            (or)   python tests/test_diffusion_null.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def test_two_sided_p_and_features():
    from src.diffusion_null import residual_features, two_sided_p
    null = np.array([-3.0, -1.0, 0.0, 1.0, 2.0])
    assert two_sided_p(null, 2.5) == 2 / 6          # one draw at least as extreme, plus the +1 correction
    assert two_sided_p(null, 0.0) == 1.0
    rng = np.random.default_rng(0)
    skew, log_kurt = residual_features(rng.normal(size=20000))
    assert abs(skew) < 0.05 and abs(log_kurt - np.log(3)) < 0.05          # a normal sample: kurtosis 3
    _, heavy = residual_features(rng.standard_t(3, size=20000))
    assert heavy > np.log(3) + 0.3


def test_diffusion_null_trains_and_samples_shapes():
    if not HAVE_TORCH:
        return
    from src.diffusion_null import DiffusionNull
    rng = np.random.default_rng(1)
    z, c = rng.normal(size=(2000, 4)), rng.normal(size=(2000, 3))
    model = DiffusionNull(cond_dim=3, steps=100, hidden=32, seed=0)
    loss = model.fit(z, c, iters=1500, batch=256)
    assert loss[-50:].mean() < loss[:50].mean()     # it learns something
    s = model.sample(c[:3], 400)
    assert s.shape == (3, 400, 4) and np.isfinite(s).all()
    assert 0.5 < s.std() < 2.0                       # roughly unit scale, like the training data
    again = DiffusionNull(cond_dim=3, steps=100, hidden=32, seed=0)
    again.fit(z, c, iters=1500, batch=256)
    assert np.allclose(again.sample(c[:3], 400), s)  # same seed, same draws


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
