import numpy as np


def random_gene_partners(mri_ids: list[str], mri_labels: np.ndarray, gene_ids: list[str],
                         gene_labels: np.ndarray, seed: int, epoch: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 814]))
    result = np.full(len(mri_ids), -1, dtype=int)
    for i, (pid, label) in enumerate(zip(mri_ids, mri_labels)):
        candidates = [j for j, gid in enumerate(gene_ids) if gid != pid and gene_labels[j] == label]
        if candidates:
            result[i] = rng.choice(candidates)
    return result


def epoch_indices(count: int, batch_size: int, seed: int, epoch: int, stream: int = 0) -> list[np.ndarray]:
    permutation = np.random.default_rng(np.random.SeedSequence([seed, epoch, stream])).permutation(count)
    return [permutation[i:i+batch_size] for i in range(0, count, batch_size)]
