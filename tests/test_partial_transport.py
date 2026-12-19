import numpy as np

from pact_gbm.transfer.partial_transport import PartialTransport, solve_partial


def test_capacities_forbidden_edges_and_mass():
    cost = np.array([[0., 2., 4.], [3., 1., 0.]])
    allowed = np.ones_like(cost, bool)
    allowed[0, 0] = False
    plan, diag = solve_partial(cost, allowed, .75)
    assert abs(plan.sum()-.75) < 1e-8
    assert plan[0, 0] == 0
    assert (np.asarray(plan.sum(1)).ravel() <= .5+1e-8).all()
    assert (np.asarray(plan.sum(0)).ravel() <= 1/3+1e-8).all()
    assert diag["status"] == "optimal"


def test_infeasible_and_empty():
    plan, diag = solve_partial(np.zeros((2, 2)), np.array([[True, False], [False, False]]), .75)
    assert diag["status"] == "infeasible_mass"
    assert plan.sum() == 0
    plan, diag = solve_partial(np.zeros((0, 2)), np.zeros((0, 2), bool))
    assert diag["status"] == "empty_block"


def test_masked_barycenters_no_nan():
    result = PartialTransport(mass=1).build(np.array([[1., 3.]]), np.array([[True, True]]),
                                          np.array([[1., np.nan], [1., 3.]]), np.array([[True, False], [True, True]]), np.ones(2))
    np.testing.assert_allclose(result.targets, [[1., 3.]])
    assert np.isfinite(result.targets).all()
    inactive = PartialTransport().build(np.ones((1, 2)), np.ones((1, 2), bool), np.ones((1, 2)), np.ones((1, 2), bool), np.zeros(2))
    assert not inactive.valid.any()
