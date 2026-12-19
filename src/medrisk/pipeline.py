"""Run the SQL in BigQuery and pull results down.

    python -m medrisk.pipeline schema      # check column names first
    python -m medrisk.pipeline analytics   # CMS payment analytics tables
    python -m medrisk.pipeline cohort      # episodes -> labels -> features -> model_table
    python -m medrisk.pipeline bqml        # in-warehouse logistic regression baseline
    python -m medrisk.pipeline extract     # download tables to data/*.parquet
    python -m medrisk.pipeline all
"""
from __future__ import annotations

import argparse
from pathlib import Path
from string import Template

from .config import DATA_DIR, SQL_DIR, load_config, template_vars

STEPS = {
    "schema": ["00_schema_check.sql"],
    "analytics": sorted(str(p.relative_to(SQL_DIR)) for p in (SQL_DIR / "analytics").glob("*.sql")),
    "cohort": sorted(str(p.relative_to(SQL_DIR)) for p in (SQL_DIR / "model").glob("*.sql")),
    "bqml": sorted(str(p.relative_to(SQL_DIR)) for p in (SQL_DIR / "bqml").glob("*.sql")),
}
EXTRACT_TABLES = ["model_table", "cohort_profile", "drg_price_variation",
                  "hospital_payment_index", "drg_payment_trend"]
# The dashboard reads data/hospital_index_summary.parquet; build it after extract with
# medrisk.pipeline.summarize_hospitals().


def render(path: Path, cfg: dict) -> str:
    return Template(path.read_text()).substitute(template_vars(cfg))


def _client(cfg):
    from google.cloud import bigquery
    return bigquery.Client(project=cfg["gcp_project"], location=cfg["location"])


def ensure_dataset(cfg) -> None:
    from google.cloud import bigquery
    ds = bigquery.Dataset(f'{cfg["gcp_project"]}.{cfg["work_dataset"]}')
    ds.location = cfg["location"]
    _client(cfg).create_dataset(ds, exists_ok=True)


def run_sql_file(rel: str, cfg: dict) -> None:
    from google.cloud import bigquery
    sql = render(SQL_DIR / rel, cfg)
    job_cfg = bigquery.QueryJobConfig(maximum_bytes_billed=int(cfg["max_gb_billed"] * 1e9))
    client = _client(cfg)
    job = client.query(sql, job_config=job_cfg)
    job.result()
    gb = (job.total_bytes_processed or 0) / 1e9
    print(f"[ok] {rel:45s} {gb:8.2f} GB processed")
    # Print the last SELECT of a script (the sanity check most files end with).
    if job.statement_type == "SCRIPT":
        children = list(client.list_jobs(parent_job=job.job_id))
        last = next((c for c in children if c.statement_type == "SELECT"), None)  # newest first
        if last is not None:
            print(last.to_dataframe().head(20).to_string(index=False))
    elif job.statement_type == "SELECT":
        print(job.to_dataframe().head(60).to_string(index=False))


def extract(cfg: dict) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    client = _client(cfg)
    work = f'{cfg["gcp_project"]}.{cfg["work_dataset"]}'
    for t in EXTRACT_TABLES:
        df = client.query(f"SELECT * FROM `{work}.{t}`").to_dataframe()
        df.to_parquet(DATA_DIR / f"{t}.parquet", index=False)
        print(f"[ok] {t:28s} {len(df):>9,} rows -> data/{t}.parquet")
    summarize_hospitals()
    (DATA_DIR / "SOURCE").write_text("bigquery\n")


def summarize_hospitals() -> None:
    import pandas as pd
    h = pd.read_parquet(DATA_DIR / "hospital_payment_index.parquet")
    h["category"] = h["readmission_national_comparison"].fillna("Not matched")
    g = h.groupby("category")
    out = pd.DataFrame({
        "hospitals": g.size(), "p05": g["payment_index"].quantile(.05),
        "q1": g["payment_index"].quantile(.25), "median": g["payment_index"].median(),
        "q3": g["payment_index"].quantile(.75), "p95": g["payment_index"].quantile(.95),
        "pooled_index": g["actual_payments"].sum() / g["expected_payments"].sum()}).reset_index()
    out.to_parquet(DATA_DIR / "hospital_index_summary.parquet", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=[*STEPS, "extract", "all", "render"])
    ap.add_argument("--file", help="with `render`: print one SQL file after substitution")
    args = ap.parse_args()
    cfg = load_config()

    if args.step == "render":
        print(render(SQL_DIR / args.file, cfg))
        return
    if cfg["gcp_project"] == "your-gcp-project-id":
        raise SystemExit("Set gcp_project in config.yaml first.")

    ensure_dataset(cfg)
    order = ["analytics", "cohort", "bqml", "extract"] if args.step == "all" else [args.step]
    for step in order:
        if step == "extract":
            extract(cfg)
        else:
            for rel in STEPS[step]:
                run_sql_file(rel, cfg)


if __name__ == "__main__":
    main()
