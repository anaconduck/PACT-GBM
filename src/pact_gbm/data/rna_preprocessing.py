from pathlib import Path

import numpy as np
import pandas as pd

from pact_gbm.data.identifiers import canonical_id
from pact_gbm.exceptions import DataError


def expression_sample_ids(path: Path, uuid_mapping: Path | None = None) -> list[str]:
    import csv
    import gzip
    from pact_gbm.data.inventory import table_header
    mapping = read_mapping(uuid_mapping, "uuid", "submitter_id") if uuid_mapping else {}
    header = table_header(path)
    candidates = [mapping.get(str(s).upper(), str(s)) for s in header[1:]]

    def valid(value):
        try:
            canonical_id(value)
            return True
        except DataError:
            return False

    if candidates and all(valid(value) for value in candidates):
        return candidates
    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    rows = []
    with opener(path, "rt", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            value = mapping.get(row[0].upper(), row[0])
            if not valid(value):
                raise DataError("Expression identifiers/orientation ambiguous; supply local UUID/aliquot to submitter mapping")
            rows.append(value)
    return rows


def read_mapping(path: Path, source: str, target: str) -> dict[str, str]:
    table = pd.read_csv(path, sep=None, engine="python", dtype=str).fillna("")
    if not {source, target} <= set(table.columns):
        raise DataError(f"Mapping requires {source},{target} columns")
    if (table.groupby(source)[target].nunique() > 1).any():
        raise DataError("Ambiguous one-to-many identifier mapping")
    return dict(zip(table[source].str.upper(), table[target]))


def read_expression(path: Path, kind: str, confirmed: bool, annotation: Path | None = None,
                    uuid_mapping: Path | None = None) -> tuple[pd.DataFrame, dict]:
    if not confirmed:
        raise DataError("Expression units must be confirmed in data.expression_confirmed")
    frame = pd.read_csv(path, sep="\t", index_col=0)
    mapping = read_mapping(uuid_mapping, "uuid", "submitter_id") if uuid_mapping else {}

    def recognizable(value: str) -> bool:
        try:
            canonical_id(str(value), mapping)
            return True
        except DataError:
            return False

    columns_ids = sum(recognizable(x) for x in frame.columns)
    row_ids = sum(recognizable(x) for x in frame.index)
    if row_ids and not columns_ids:
        frame = frame.T
    elif not columns_ids or row_ids:
        raise DataError("Expression orientation ambiguous or identifiers unmapped")
    frame.columns = [mapping.get(str(x).upper(), str(x)) for x in frame.columns]
    genes = frame.index.astype(str)
    if annotation:
        gene_map = read_mapping(annotation, "source_id", "symbol")
        stripped = genes.str.replace(r"^(ENSG\d+)\.\d+$", r"\1", regex=True)
        genes = pd.Index([gene_map.get(x.upper(), "") for x in stripped])
    elif genes.str.match(r"^ENSG\d+").any() or genes.str.fullmatch(r"\d+").all():
        raise DataError("Ensembl/Entrez expression requires local source_id,symbol annotation")
    frame.index = genes
    unmapped = int((frame.index == "").sum())
    frame = frame.loc[frame.index != ""].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise DataError("Expression contains nonfinite/missing values; no implicit imputation is enabled")
    duplicates = int(frame.index.duplicated().sum())
    if kind == "raw_counts":
        if (frame.to_numpy() < 0).any():
            raise DataError("Raw counts must be nonnegative")
        frame = frame.groupby(level=0, sort=True).sum()
        library = frame.sum(axis=0)
        if (library <= 0).any():
            raise DataError("Raw-count sample has zero library size")
        frame = np.log2(frame.div(library, axis=1) * 1e6 + 1)
    elif kind in {"normalized_expression", "log_normalized_expression"}:
        frame = frame.groupby(level=0, sort=True).median()
    else:
        raise DataError(f"Unsupported expression kind: {kind}")
    return frame, {"input_kind": kind, "duplicates": duplicates, "unmapped_genes": unmapped,
                   "transform": "log2(CPM+1)" if kind == "raw_counts" else "identity",
                   "genes": len(frame), "samples": len(frame.columns)}
