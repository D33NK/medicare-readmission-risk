from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def template_vars(cfg: dict) -> dict[str, str]:
    """Values substituted into ${...} placeholders in the SQL files."""
    omop_project, omop_dataset = cfg["sources"]["omop"].split(".", 1)
    cols, cohort = cfg["columns"], cfg["cohort"]
    return {
        "OMOP": cfg["sources"]["omop"],
        "OMOP_PROJECT": omop_project,
        "OMOP_DATASET": omop_dataset,
        "CMS": cfg["sources"]["cms"],
        "WORK": f'{cfg["gcp_project"]}.{cfg["work_dataset"]}',
        "CONDITION_START": cols["condition_start"],
        "CONDITION_END": cols["condition_end"],
        "IP_TYPE": str(cfg["claim_types"]["inpatient"]),
        "OP_TYPE": str(cfg["claim_types"]["outpatient"]),
        "DRUG_START": cols["drug_start"],
        "PROCEDURE_DATE": cols["procedure_date"],
        "INDEX_START": str(cohort["index_start"]),
        "LOOKBACK_DAYS": str(cohort["lookback_days"]),
        "FOLLOWUP_DAYS": str(cohort["followup_days"]),
        "N_BOOT": str(cfg["model"]["bq_bootstrap"]),
    }
