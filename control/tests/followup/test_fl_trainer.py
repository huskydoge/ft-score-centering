"""FrozenLake tabular trainer: on-policy equivalence, baselines, exact evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from sc_rl.followup import frozenlake as fl
from sc_rl.followup.config import FURunSpec, load_matrix
from sc_rl.followup.fl_trainer import FrozenLakeTrainer
from sc_rl.utils import read_jsonl


@pytest.fixture(scope="module")
def M():
    return load_matrix()


def trainer(M, tmp_path, method, baseline, lag=0, seed=3, nominal=6000):
    spec = FURunSpec(f"fl.{baseline}.{method}.L{lag}", "test", "test", "frozenlake", method, seed, lag, nominal,
                     {"baseline": baseline})
    return FrozenLakeTrainer(spec, M, tmp_path)


@pytest.mark.parametrize("baseline", ["group_loo", "oracle_state"])
def test_lag0_tis_equals_tis_sc(M, tmp_path, baseline):
    """p = q: the weighted centre is zero, so the lag-0 SC branch duplicates TIS (it is merged in the matrix)."""
    a = trainer(M, tmp_path / "a", "tis", baseline)
    b = trainer(M, tmp_path / "b", "tis_sc", baseline)
    assert a.run() == "complete" and b.run() == "complete"
    ja = [e["learner"]["exact_success"] for e in read_jsonl(a.run_dir / "eval.jsonl")]
    jb = [e["learner"]["exact_success"] for e in read_jsonl(b.run_dir / "eval.jsonl")]
    assert np.allclose(ja, jb, atol=1e-12, rtol=0)
    ma = read_jsonl(a.run_dir / "metrics.jsonl")
    assert all(m["center_grad_norm"] < 1e-12 for m in ma)
    assert all(abs(m["exact_cos_E_gstar"] - 1.0) < 1e-9 for m in ma if np.isfinite(m["exact_cos_E_gstar"]))


def test_group_loo_excludes_own_return():
    G = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    b = fl.group_loo_baseline(G, 4)
    for i in range(8):
        g = i // 4
        others = [j for j in range(4 * g, 4 * g + 4) if j != i]
        assert b[i] == pytest.approx(G[others].mean())


def test_oracle_state_baseline_and_exact_eval(M, tmp_path):
    tr = trainer(M, tmp_path, "tis", "oracle_state", lag=2)
    logits = np.random.default_rng(0).standard_normal((16, 4))
    q = np.exp(logits - logits.max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    ex = fl.exact_values(tr.mdp, q)
    assert tr.J(logits) == pytest.approx(float(ex["J"]), abs=1e-12)
    assert ex["V"][tr.H].max() == 0.0                                   # no value beyond the horizon
    term = tr.info["terminal_mask"]
    assert np.abs(ex["V"][:, term]).max() == 0.0                         # absorbing terminals carry no return
    assert 0.0 < tr.J0 < tr.J_star < 1.0
