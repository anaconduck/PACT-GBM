from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from pact_gbm.exceptions import DataError


def read_gmt(path: Path, require_50: bool = True) -> dict[str, set[str]]:
    result = {}
    with path.open() as f:
        for line in f:
            fields = line.strip().split("\t")
            if len(fields) < 3 or fields[0] in result:
                raise DataError("Malformed or duplicate GMT pathway")
            result[fields[0]] = set(fields[2:])
    if require_50 and (len(result) != 50 or not all(x.startswith("HALLMARK_") for x in result)):
        raise DataError("Primary protocol requires exactly 50 human Hallmark gene sets")
    return dict(sorted(result.items()))


def mean_rank_scores(
    expression: np.ndarray,
    genes: list[str],
    gene_sets: dict[str, set[str]],
    min_genes: int = 5,
    min_coverage: float = 0.2,
    *,
    use_ranks: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    # expression: samples x genes; panel is assay-defined, independent of outcomes.
    if expression.ndim != 2 or expression.shape[1] != len(genes) or len(genes) < 2:
        raise DataError("Rank scoring requires samples x >=2 genes and a matching panel")
    if not np.isfinite(expression).all() or len(set(genes)) != len(genes):
        raise DataError("Rank scoring requires finite unique gene measurements")
    ranks = (
        (rankdata(expression, axis=1, method="average") - 1) / (len(genes) - 1) if use_ranks else expression
    )
    indices = {g: i for i, g in enumerate(genes)}
    scores = np.zeros((len(expression), len(gene_sets)), dtype=np.float64)
    mask = np.zeros_like(scores, dtype=bool)
    coverage = []
    for m, (name, members) in enumerate(sorted(gene_sets.items())):
        present = sorted(members & indices.keys())
        ratio = len(present) / len(members)
        valid = len(present) >= min_genes and ratio >= min_coverage
        if valid:
            scores[:, m] = ranks[:, [indices[g] for g in present]].mean(axis=1)
            mask[:, m] = True
        coverage.append(
            {
                "pathway": name,
                "measured": len(present),
                "total": len(members),
                "coverage": ratio,
                "valid": valid,
            }
        )
    return scores, mask, coverage


def mean_expression_scores(expression, genes, gene_sets, min_genes=5, min_coverage=0.2):
    return mean_rank_scores(expression, genes, gene_sets, min_genes, min_coverage, use_ranks=False)


class FoldPathwayTransform:
    def fit(self, train_ids: list[str], scores: np.ndarray, mask: np.ndarray) -> "FoldPathwayTransform":
        if len(train_ids) != len(scores) or len(set(train_ids)) != len(train_ids):
            raise DataError("Transform requires unique matching fit IDs")
        valid = mask & np.isfinite(scores)
        count = valid.sum(axis=0)
        clean = np.where(valid, scores, 0)
        self.mean = clean.sum(axis=0) / np.maximum(count, 1)
        self.std = np.sqrt(np.where(valid, (clean - self.mean) ** 2, 0).sum(axis=0) / np.maximum(count, 1))
        self.valid = (count >= 2) & (self.std > 1e-10)
        self.std = np.where(self.valid, self.std, 1)
        self.ids = list(train_ids)
        return self

    def transform(self, scores: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid = mask & self.valid & np.isfinite(scores)
        return np.where(valid, (np.where(valid, scores, self.mean) - self.mean) / self.std, 0), valid

    def metadata(self) -> dict:
        return {"fit_ids": self.ids, "mean": self.mean, "std": self.std, "valid": self.valid}
