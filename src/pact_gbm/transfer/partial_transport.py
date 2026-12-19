import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from pact_gbm.exceptions import DataError, ResourceError


@dataclass
class TransportResult:
    targets: np.ndarray
    valid: np.ndarray
    confidence: np.ndarray
    plan: sparse.csr_matrix
    diagnostics: dict


def solve_partial(
    cost: np.ndarray, allowed: np.ndarray, mass: float = 0.75, max_edges: int = 1_000_000
) -> tuple[sparse.csr_matrix, dict]:
    ns, nt = cost.shape
    empty = sparse.csr_matrix((ns, nt), dtype=np.float64)
    if not ns or not nt or mass == 0:
        return empty, {"status": "empty_block", "transported_mass": 0.0}
    if not 0 <= mass <= 1:
        raise DataError("Transport mass must be within [0,1]")
    row, col = np.where(allowed & np.isfinite(cost))
    edges = len(row)
    if edges > max_edges:
        raise ResourceError(f"OT edges {edges} exceed max_edges={max_edges}; no silent subsampling")
    if not edges:
        return empty, {"status": "no_admissible_edges", "transported_mass": 0.0}
    edge_index = np.arange(edges)
    capacities = np.r_[np.full(ns, 1 / ns), np.full(nt, 1 / nt)]
    constraints = sparse.coo_matrix(
        (np.ones(edges * 2), (np.r_[row, ns + col], np.r_[edge_index, edge_index])), shape=(ns + nt, edges)
    ).tocsr()
    feasibility = linprog(
        -np.ones(edges), A_ub=constraints, b_ub=capacities, bounds=(0, None), method="highs"
    )
    if not feasibility.success:
        raise DataError(f"Transport feasibility solver failed: {feasibility.message}")
    feasible_mass = float(-feasibility.fun)
    if feasible_mass + 1e-9 < mass:
        return empty, {
            "status": "infeasible_mass",
            "requested_mass": mass,
            "maximum_mass": feasible_mass,
            "transported_mass": 0.0,
        }
    values = cost[row, col]
    positive = values[values > 1e-12]
    scale = float(np.median(positive)) if len(positive) else 1.0
    solution = linprog(
        values / scale,
        A_ub=constraints,
        b_ub=capacities,
        A_eq=sparse.csr_matrix(np.ones((1, edges))),
        b_eq=[mass],
        bounds=(0, None),
        method="highs",
    )
    if not solution.success:
        raise DataError(f"Partial OT solver failed: {solution.message}")
    plan = sparse.coo_matrix((solution.x, (row, col)), shape=(ns, nt)).tocsr()
    row_mass = np.asarray(plan.sum(1)).ravel()
    col_mass = np.asarray(plan.sum(0)).ravel()
    if (
        not np.isfinite(solution.x).all()
        or solution.x.min() < -1e-8
        or (row_mass > 1 / ns + 1e-8).any()
        or (col_mass > 1 / nt + 1e-8).any()
        or abs(plan.sum() - mass) > 1e-8
    ):
        raise DataError("Partial OT violated mass/capacity constraints")
    return plan, {
        "status": "optimal",
        "transported_mass": float(plan.sum()),
        "requested_mass": mass,
        "maximum_mass": feasible_mass,
        "cost_scale": scale,
        "objective": float(values @ solution.x),
        "edges": edges,
        "forbidden_mass": 0.0,
    }


class PartialTransport:
    def __init__(self, mass: float = 0.75, max_edges: int = 1_000_000, min_shared: int = 1):
        self.mass, self.max_edges, self.min_shared = mass, max_edges, min_shared

    def build(
        self,
        predictions: np.ndarray,
        prediction_mask: np.ndarray,
        bank: np.ndarray,
        bank_mask: np.ndarray,
        weights: np.ndarray,
        forbidden_edges: np.ndarray | None = None,
    ) -> TransportResult:
        ns, nt, nm = len(predictions), len(bank), bank.shape[1]
        target = np.zeros((ns, nm))
        valid = np.zeros_like(target, dtype=bool)
        if not np.any(weights > 0) or not ns or not nt:
            return TransportResult(
                target, valid, np.zeros(ns), sparse.csr_matrix((ns, nt)), {"status": "inactive"}
            )
        if ns * nt > self.max_edges:
            raise ResourceError(f"Transport block {ns}x{nt} exceeds configured edge budget before allocation")
        cost = np.zeros((ns, nt), dtype=np.float64)
        denom = np.zeros_like(cost)
        shared = np.zeros_like(cost, dtype=int)
        for m in np.flatnonzero(weights > 0):
            ok = prediction_mask[:, m, None] & bank_mask[None, :, m]
            difference = (
                np.where(prediction_mask[:, m], predictions[:, m], 0)[:, None]
                - np.where(bank_mask[:, m], bank[:, m], 0)[None, :]
            )
            cost += np.where(ok, weights[m] * difference**2, 0)
            denom += weights[m] * ok
            shared += ok
        allowed = (denom > 1e-12) & (shared >= self.min_shared)
        if forbidden_edges is not None:
            allowed &= ~forbidden_edges
        cost /= np.maximum(denom, 1e-12)
        start = time.perf_counter()
        plan, diagnostics = solve_partial(cost, allowed, self.mass, self.max_edges)
        row_mass = np.asarray(plan.sum(1)).ravel()
        diagnostics.update(
            solver_seconds=time.perf_counter() - start,
            supported=int((row_mass > 1e-12).sum()),
            zero_rows=int((row_mass <= 1e-12).sum()),
            row_violation=max(0, float(row_mass.max() - 1 / ns)),
            column_violation=max(0, float(plan.sum(axis=0).max() - 1 / nt)),
            plan_bytes=plan.data.nbytes + plan.indices.nbytes + plan.indptr.nbytes,
        )
        target_denom = plan @ bank_mask.astype(float)
        clean_bank = np.where(bank_mask, bank, 0)
        valid = target_denom > 1e-12
        target = np.divide(plan @ clean_bank, target_denom, out=target, where=valid)
        return TransportResult(target, valid, np.minimum(1, row_mass * ns), plan, diagnostics)
