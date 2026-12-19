from pact_gbm.exceptions import DataError
from pact_gbm.models.pact import PACTModel

MAIN = ["mri_only", "adapted_mm_ef", "adapted_mm_lf", "adapted_mm_moe", "generic_paired_kd",
        "paired_absolute_pathway", "paired_residual_only", "pact_gbm"]
ABLATIONS = ["no_class_residual", "no_reliability", "no_unpaired_transfer", "no_true_pair_supervision",
             "random_class_matched_targets"]
CONTROLS = ["label_smoothing", "class_prototype", "random_targets", "within_class_gene_shuffle"]
METHODS = MAIN + ABLATIONS + CONTROLS + ["gene_only", "late_logits", "dense_attention"]


def build_model(config, method: str) -> PACTModel:
    if method not in METHODS:
        raise DataError(f"Unknown method {method}; choose {METHODS}")
    return PACTModel(config.model, config.path(config.model.weights), method, config.synthetic)
