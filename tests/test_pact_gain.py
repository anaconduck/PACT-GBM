import numpy as np
from scipy.optimize import check_grad
from external_data import transfer as t, robust


def test_gain_gradient():
    rng = np.random.default_rng(11)
    design = rng.normal(size=(10, 6))
    y = np.arange(10) % 2
    edges = np.arange(1, 10, 2), np.arange(0, 10, 2), np.eye(5) / 5
    args = design, y, edges, 0.4, rng.uniform(0.5, 1.5, 10), rng.random(10), rng.random(10)
    error = check_grad(
        lambda z: t.objective(z, *args)[0], lambda z: t.objective(z, *args)[1], rng.normal(size=7)
    )
    assert error < 1e-5


def test_gains_budget_and_mri_fallback():
    y = np.array([1, 1, 0, 0, 0, 1])
    rows = np.arange(4)
    meta = dict(
        active=True, positive=rows[:2], negative=rows[2:], plan=np.eye(2) * 0.375, sample_weight=np.ones(6)
    )
    base = np.full(4, 0.5)
    joint = np.array([0.75, 0.25, 0.25, 0.75])
    teacher = base, joint, []
    terms, a = t.prepare(meta, y, rows, teacher, t.PRIMARY)
    np.testing.assert_allclose(terms["kd_weight"], [0.75, 0, 0.75, 0, 0, 0])
    assert a["retained"] == 0.375 and a["rank_strength"] == 1.5
    np.testing.assert_allclose(terms["plan"], [[0.28125, 0], [0, 0]])
    control, b = t.prepare(meta, y, rows, teacher, "gain_budget")
    assert a["kd_mass"] == b["kd_mass"] and a["retained"] == b["retained"]
    np.testing.assert_allclose(control["plan"], meta["plan"])
    assert np.ptp(control["kd_weight"][rows]) == 0
    terms, a = t.prepare(meta, y, rows, (base, base, []), t.PRIMARY)
    assert not a["transfer_active"]
    x = np.random.default_rng(2).normal(size=(6, 4))
    sites = np.arange(6) % 3
    pure = robust.fit(x, y, sites, dict(meta, active=False), (0, 4))
    fallback = robust.fit(x, y, sites, terms, (0, 4))
    np.testing.assert_array_equal(robust.predict(x, pure), robust.predict(x, fallback))


def test_paired_teachers_inner_independence():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(30, 2093))
    y = np.arange(30) % 2
    ids = list(map(str, range(len(x))))
    rows = np.arange(2, 26)
    z = rng.normal(size=(24, 8))
    z[:, 0] = np.nan
    a, b, cuts = t.teach(x, y, rows, z, ids, 17)
    probe = np.isin(rows, list(map(int, cuts[0]["held"])))
    changed = z.copy()
    changed[probe] = 1e6
    u, v, _ = t.teach(x, y, rows, changed, ids, 17)
    np.testing.assert_allclose(a, u)
    assert not np.allclose(b[probe], v[probe])
    # Altering other held RNA cannot influence the first held patient's probability.
    i = np.flatnonzero(probe)[0]
    changed[i] = z[i]
    _, v, _ = t.teach(x, y, rows, changed, ids, 17)
    np.testing.assert_allclose(b[i], v[i])
    a, b, _ = t.teach(x, y, rows, np.zeros_like(z), ids, 17)
    np.testing.assert_array_equal(a, b)


def test_inactive_ot_still_matches_distillation_budget():
    y = np.array([0, 1, 0, 1])
    teacher = (np.full(4, 0.5), np.array([0.1, 0.4, 0.2, 0.6]), [])
    meta = dict(active=False, plan=np.zeros((2, 2)))
    first, a = t.prepare(meta, y, np.arange(4), teacher, t.PRIMARY)
    flat, b = t.prepare(meta, y, np.arange(4), teacher, "gain_budget")
    assert not first["active"] and not flat["active"]
    assert a["kd_mass"] == b["kd_mass"] > 0 and np.ptp(flat["kd_weight"]) == 0
