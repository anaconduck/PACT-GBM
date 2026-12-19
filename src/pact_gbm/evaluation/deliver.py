"""Local reporting from completed experiments."""

import shutil

import pandas as pd
from pact_gbm.evaluation.manuscript import classification, table, sensitivity, pathways, NAMES
from pact_gbm.evaluation.panels import figures
from pact_gbm.training.study import MAIN, ABL
from pact_gbm.training.design import directory
from pact_gbm.utils.io import read_json, write_json, atomic_path


def generate(study, action="report"):
    pre = study.root.name == "preflight"
    if pre and not any((directory(study) / "oof").glob("*.csv")):
        from pact_gbm.exceptions import DataError

        raise DataError("No matching preflight predictions. Existing reports have been preserved.")
    cfg = study.cfg
    reports = cfg.path("reports/preflight" if pre else "reports")
    reports.mkdir(exist_ok=True, parents=True)
    out = cfg.path("results/preflight/tables" if pre else "results/tables")
    table(out, "table1_cohort_composition", read_json(cfg.path("reports/audit/gate.json"))["counts"])
    from pact_gbm.evaluation.integrity import inspect_jobs

    inspect_jobs(study, out)
    frames = classification(study, out)
    ext = classification(study, out, True)
    if not frames:
        table(out, "table3_ablation", [dict(model=m, status="NOT_RUN") for m in [MAIN[-1]] + ABL])
    shutil.copyfile(
        out / ("table2_classification_external.tex" if ext else "table2_classification_internal.tex"),
        out / "table2_classification.tex",
    )
    sensitivity(study, out)
    pathways(study, out)
    if action in ("figures", "report", "all"):
        figures(study, out)
    if action in ("report", "tables", "all"):
        with atomic_path(out / "manuscript.xlsx") as path:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                for source in sorted(out.glob("table*.csv")) + [out / "all_50_pathways.csv"]:
                    pd.read_csv(source).to_excel(writer, sheet_name=source.stem[:31], index=False)
    title = "Pendahuluan, satu seed, tanpa tuning" if pre else "Evaluasi development"
    text = f"# PACT-GBM · {title}\n\nProtokol {study.fingerprint}. Positif GBM, negatif astro atau oligo. Prediksi hanya dari MRI.\n\n"
    for source in sorted(out.glob("table*.csv")):
        data = pd.read_csv(source)
        data = data[
            [
                k
                for k in data
                if k
                in [
                    "model",
                    "subset",
                    "total",
                    "gbm",
                    "astro",
                    "oligo",
                    "pathway",
                    "status",
                    "fraction",
                    "drop",
                    "pact_rho",
                    "ridge_rho",
                    "pact_er",
                    "ridge_er",
                ]
                + NAMES
            ]
        ]
        text += (
            "## " + source.stem + "\n\n" + data.fillna("—").to_markdown(index=False, floatfmt=".4f") + "\n\n"
        )
    text += "Nilai dalam proporsi. Kolom kosong berarti estimasi tidak tersedia. Interval bootstrap bersyarat pada model terlatih. Cakupan head residual yang tidak lengkap tidak digunakan untuk klaim prediksi RNA.\n"
    (reports / "research_report.md").write_text(text)
    write_json(
        reports / "report_status.json",
        dict(
            protocol=study.fingerprint,
            location=str(directory(study)),
            internal=list(frames),
            external=list(ext),
        ),
    )
    return str(out)
