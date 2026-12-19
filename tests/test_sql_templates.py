"""Every SQL file must render with the config: no unfilled ${...} placeholders."""
import re

from medrisk.config import SQL_DIR, load_config
from medrisk.pipeline import render


def test_all_sql_renders():
    cfg = load_config()
    files = list(SQL_DIR.rglob("*.sql"))
    assert len(files) >= 9
    for f in files:
        sql = render(f, cfg)
        assert "${" not in sql, f
        assert not re.search(r"\$\w", sql), f


def test_features_never_look_past_discharge():
    sql = (SQL_DIR / "model" / "12_features.sql").read_text()
    assert "next_adm" not in sql and "readmit" not in sql and "death" not in sql
