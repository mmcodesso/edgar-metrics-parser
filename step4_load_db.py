# -*- coding: utf-8 -*-
"""Load metrics CSV into a PostgreSQL database and attach readable text.

This script reads the ``edgar_metrics.csv`` file produced by
``step3_metrics.py`` and inserts its contents into a PostgreSQL table.
Before insertion, it loads the corresponding extracted text for each row and
stores it in a new column named ``readable_text``.

Configuration values are read from ``config.ini``. The script expects database
parameters under a ``[database]`` section. Example::

    [database]
    host = localhost
    port = 5432
    user = postgres
    password = mypassword
    dbname = edgar
    table = edgar_metrics

If the section or any values are missing, sensible defaults are used.
"""

import configparser
import logging
import os
from typing import Any, Dict, Optional

import pandas as pd
from sqlalchemy import create_engine

CONFIG_FILE = "config.ini"
DEFAULT_LOG_DIR = "logs"
DEFAULT_LOG_FILENAME = "step4_load_db.log"
DEFAULT_METRICS_DIR = "metrics"
DEFAULT_METRICS_FILENAME = "edgar_metrics.csv"

logger = logging.getLogger(__name__)


def setup_logging(log_dir: str, log_filename: str, level: str) -> None:
    """Configure simple logging to file and stdout."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_filename)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root_logger = logging.getLogger()
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    root_logger.setLevel(log_level)
    logger.info(
        "Logging initialised. Level: %s", logging.getLevelName(log_level)
    )


def prompt_for_value(prompt: str, default: str) -> str:
    """Prompt the user for a value showing a default."""
    inp = input(f"{prompt} [{default}]: ")
    return inp.strip() if inp.strip() else default


def load_config() -> Optional[Dict[str, Any]]:
    """Load configuration and prompt for missing values."""
    parser = configparser.ConfigParser()
    changed = False

    if os.path.exists(CONFIG_FILE):
        parser.read(CONFIG_FILE)
    else:
        print(f"Config file '{CONFIG_FILE}' not found. Creating a new one.")
        changed = True

    if "settings" not in parser:
        parser["settings"] = {}
        changed = True
    settings = parser["settings"]

    data_dir = settings.get("data_dir")
    if not data_dir:
        data_dir = prompt_for_value(
            "Enter directory to store data and metrics", "./data"
        )
        settings["data_dir"] = data_dir
        changed = True

    log_level = settings.get("log_level", "INFO").upper()
    settings["log_level"] = log_level

    if "database" not in parser:
        parser["database"] = {}
        changed = True
    db = parser["database"]

    def get_db_value(key: str, prompt_text: str, default: str) -> (str, bool):
        val = db.get(key)
        if not val:
            val = prompt_for_value(prompt_text, default)
            db[key] = val
            return val, True
        return val, False

    host, host_changed = get_db_value(
        "host", "Enter database host", "localhost"
    )
    port, port_changed = get_db_value(
        "port", "Enter database port", "5432"
    )
    user, user_changed = get_db_value(
        "user", "Enter database user", "postgres"
    )
    password, pwd_changed = get_db_value(
        "password", "Enter database password", ""
    )
    dbname, name_changed = get_db_value(
        "dbname", "Enter database name", "edgar"
    )
    table, table_changed = get_db_value(
        "table", "Enter table name for metrics", "edgar_metrics"
    )

    changed = (
        changed
        or host_changed
        or port_changed
        or user_changed
        or pwd_changed
        or name_changed
        or table_changed
    )

    if changed:
        with open(CONFIG_FILE, "w", encoding="utf-8") as configfile:
            parser.write(configfile)
        print(f"Configuration saved to {CONFIG_FILE}")

    metrics_dir = os.path.join(data_dir, DEFAULT_METRICS_DIR)
    metrics_file = os.path.join(metrics_dir, DEFAULT_METRICS_FILENAME)

    return {
        "data_dir": data_dir,
        "log_level": log_level,
        "metrics_file": metrics_file,
        "db_host": host,
        "db_port": port,
        "db_user": user,
        "db_password": password,
        "db_name": dbname,
        "db_table": table,
    }


def build_text_path(data_dir: str, row: pd.Series) -> str:
    """Construct the path to the extracted text file for a metrics row."""
    form_type = row.get("form_type")
    item_number = row.get("item_number")
    accession = row.get("accession_number")

    # Derive year from filing_date only
    year = None
    date_val = row.get("filing_date")
    if pd.notnull(date_val):
        year = str(date_val)[:4]
    else:
        year = ""

    return os.path.join(
        data_dir,
        "extract",
        str(form_type),
        str(item_number),
        str(year),
        f"{accession}.txt",
    )


def load_text(data_dir: str, row: pd.Series) -> Optional[str]:
    """Return the text content for a metrics row."""
    path = build_text_path(data_dir, row)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        logger.warning("Text file not found: %s", path)
        return None
    except Exception as exc:
        logger.error("Error reading %s: %s", path, exc)
        return None


def main() -> None:
    cfg = load_config()
    if cfg is None:
        return

    setup_logging(DEFAULT_LOG_DIR, DEFAULT_LOG_FILENAME, cfg["log_level"])

    metrics_file = cfg["metrics_file"]
    if not os.path.exists(metrics_file):
        logger.error("Metrics CSV not found: %s", metrics_file)
        return

    logger.info("Loading metrics from %s", metrics_file)
    df = pd.read_csv(metrics_file, dtype=str, low_memory=False)

    logger.info("Loading readable text for %d rows", len(df))
    df["readable_text"] = df.apply(
        lambda r: load_text(cfg["data_dir"], r),
        axis=1,
    )

    db_url = (
        f"postgresql+psycopg2://{cfg['db_user']}:{cfg['db_password']}@"
        f"{cfg['db_host']}:{cfg['db_port']}/{cfg['db_name']}"
    )
    engine = create_engine(db_url)

    logger.info("Writing data to table '%s'", cfg["db_table"])
    df.to_sql(cfg["db_table"], engine, if_exists="append", index=False)
    logger.info("Inserted %d rows into %s", len(df), cfg["db_table"])


if __name__ == "__main__":
    main()
