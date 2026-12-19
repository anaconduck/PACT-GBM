"""Public entry point for the fixed PACT protocol."""

import argparse
import sys

PREP = ("doctor", "audit", "prepare", "split", "cache", "cache-multiscale", "cache-spatial")


def smoke():
    """Check the final model in memory without creating a patient report."""
    import numpy as np
    import torch
    from .model import fit_partition, predict_primary

    torch.set_num_threads(2)
    x = np.random.default_rng(17).normal(size=(48, 6))
    y = np.arange(len(x)) % 2
    ids = list(map(str, range(len(x))))
    state, audit = fit_partition(x, y, ids, bank=(ids, x[:, :2], y), epochs=3)
    if not audit["active"] or not np.isfinite(predict_primary(x, state)).all():
        raise RuntimeError("PACT smoke failed")
    print("PASS | synthetic PACT check | no results written")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "pact",
            "routing",
            "evaluate-all",
            "external-audit",
            "external-evaluate",
            "explain",
            *PREP,
            "smoke",
        ),
    )
    if not args:
        parser.print_help()
        return 0
    command = parser.parse_args(args[:1]).command
    if command.startswith("external-") or command == "explain":
        from .external import main as external

        return external(command, args[1:])
    if command in ("pact", "routing", "evaluate-all"):
        from .experiment import main as evaluate

        return evaluate(
            (["--full"] if command == "evaluate-all" else ["--routing"] if command == "routing" else [])
            + args[1:]
        )
    if command == "smoke":
        argparse.ArgumentParser(description=smoke.__doc__).parse_args(args[1:])
        return smoke()
    from pact_gbm.runner import main as prepare

    return prepare(args)
