# -*- coding: utf-8 -*-
"""
Script to calculate text metrics for footnotes text from PostgreSQL database.

This script retrieves footnotes text records from a PostgreSQL database, 
calculates various linguistic and sentiment metrics for each footnote text,
and saves the results to a new table called 'footnotes_metrics'.

It leverages multiprocessing to accelerate the processing of individual records and
follows the same metrics calculation approach as step3_metrics.py. Configuration
is loaded from 'config.ini'.
"""

import configparser
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import spacy 
from tqdm import tqdm
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# Necessary for multiprocessing support, especially on Windows when frozen
import multiprocessing
multiprocessing.freeze_support()

from functions.metrics_items import analyze_text_metrics, load_dictionaries_from_path, load_nlp_model


# --- Global Constants and Configuration ---
CONFIG_FILE: str = "config.ini"
DEFAULT_LOG_DIR: str = 'logs'  # Log directory relative to script location
DEFAULT_LOG_FILENAME: str = 'step3_footnotes_metrics.log'  # Log Filename
DEFAULT_DICTIONARIES_PATH: str = 'dictionaries' # Path to dictionaries relative to script location
DEFAULT_MAX_WORKERS: Optional[int] = None  # Default to None for auto-detection
DEFAULT_BATCH_SIZE: int = 100  # Number of records to process at once

# --- Logger Setup ---
logger = logging.getLogger(__name__)

# --- Configuration Class ---
class Config:
    """Holds configuration values loaded from config.ini."""
    data_dir: str
    log_level: str
    max_workers: Optional[int]
    dictionaries_path: str
    db_host: str
    db_port: str
    db_user: str
    db_password: str
    db_name: str
    source_table: str
    target_table: str
    batch_size: int
    record_limit: int


# --- Logging Setup Function ---
def setup_logging(log_dir: str, log_filename: str, level: str):
    """Configures logging to output messages to both a file and the console."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    log_filepath = None

    try:
        # Ensure log_dir is relative to the script's directory if it's not absolute
        if not os.path.isabs(log_dir):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            log_dir = os.path.join(script_dir, log_dir)

        os.makedirs(log_dir, exist_ok=True)
        log_filepath = os.path.join(log_dir, log_filename)
        log_mode = 'a'  # Always append for this script
    except OSError as e:
        print(
            f"Warning: Unable to create log directory {log_dir}: {e}. File logging may fail.")
        log_filepath = None
        log_mode = 'w'

    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    root_logger = logging.getLogger()

    # Clear existing handlers cautiously
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # File Handler
    if log_filepath:
        try:
            file_handler = logging.FileHandler(
                log_filepath, encoding='utf-8', mode=log_mode)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except OSError as e:
            print(
                f"Error: Failed to establish file logging to {log_filepath}: {e}")
            log_filepath = "Failed"

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    root_logger.setLevel(log_level)

    # Log configuration status
    if root_logger.hasHandlers():
        log_file_status = log_filepath if log_filepath != "Failed" and log_filepath is not None else "Not Created/Failed"
        effective_level = logging.getLevelName(root_logger.getEffectiveLevel())
        logger.info("Logging initialized. Level: %s. Output File: %s",
                    effective_level, log_file_status)
    else:
        print(
            f"Critical Error: Logging setup failed. No handlers could be added. Level requested: {level.upper()}")


# --- Configuration File Handling ---
def load_config() -> Optional[Dict[str, Any]]:
    """Loads configuration from the CONFIG_FILE."""
    config_parser = configparser.ConfigParser(
        interpolation=None)  # Disable interpolation
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, CONFIG_FILE)

    if not os.path.exists(config_path):
        print(f"Error: Configuration file '{config_path}' not found.")
        return None

    try:
        config_parser.read(config_path, encoding='utf-8')
        config_dict = {}
        
        # Load settings section
        if 'settings' in config_parser:
            cfg_section = config_parser['settings']
            config_dict.update({
                'data_dir': cfg_section.get('data_dir', "./data"),
                'log_level': cfg_section.get('log_level', "INFO").upper(),
                'dictionaries_path': cfg_section.get('dictionaries_path', DEFAULT_DICTIONARIES_PATH),
            })
            
            # Max Workers with validation
            try:
                max_workers_str = cfg_section.get('max_workers')
                if max_workers_str:
                    max_workers_val = int(max_workers_str)
                    config_dict['max_workers'] = max_workers_val if max_workers_val > 0 else DEFAULT_MAX_WORKERS
                else:
                    config_dict['max_workers'] = DEFAULT_MAX_WORKERS
            except ValueError:
                logger.warning(
                    "Invalid non-integer value for 'max_workers' in config. Using default (%s).", DEFAULT_MAX_WORKERS)
                config_dict['max_workers'] = DEFAULT_MAX_WORKERS
            except KeyError:
                config_dict['max_workers'] = DEFAULT_MAX_WORKERS

        # Load database section
        if 'database' in config_parser:
            db_section = config_parser['database']
            config_dict.update({
                'db_host': db_section.get('host', 'localhost'),
                'db_port': db_section.get('port', '5432'),
                'db_user': db_section.get('user', 'postgres'),
                'db_password': db_section.get('password', ''),
                'db_name': db_section.get('dbname', 'edgar'),
            })
        else:
            logger.error("Configuration file '%s' lacks the required [database] section.", config_path)
            return None

        # Load footnotes section (optional with defaults)
        if 'footnotes' in config_parser:
            footnotes_section = config_parser['footnotes']
            config_dict.update({
                'source_table': footnotes_section.get('source_table', 'footnotes'),
                'target_table': footnotes_section.get('target_table', 'footnotes_metrics'),
                'batch_size': int(footnotes_section.get('batch_size', DEFAULT_BATCH_SIZE)),
                'record_limit': int(footnotes_section.get('record_limit', 50000)),
            })
        else:
            config_dict.update({
                'source_table': 'footnotes',
                'target_table': 'footnotes_metrics',
                'batch_size': DEFAULT_BATCH_SIZE,
                'record_limit': 50000,
            })

        return config_dict
    except configparser.Error as e:
        logger.error("Error parsing configuration file '%s': %s",
                     config_path, e)
        return None
    except Exception as e:
        logger.error("Unexpected error reading configuration file '%s': %s",
                     config_path, e, exc_info=True)
        return None


def process_config() -> Config:
    """Loads and validates configuration, returning a Config object or raising SystemExit."""
    cfg_dict = load_config()
    if cfg_dict is None:
        print(
            f"Fatal Error: Failed to load configuration from {CONFIG_FILE}. Exiting.")
        raise SystemExit("Configuration load failed.")

    config_obj = Config()
    try:
        # --- Assign mandatory fields ---
        config_obj.data_dir = cfg_dict['data_dir']
        config_obj.log_level = cfg_dict['log_level']
        config_obj.max_workers = cfg_dict['max_workers']
        config_obj.dictionaries_path = cfg_dict['dictionaries_path']
        config_obj.db_host = cfg_dict['db_host']
        config_obj.db_port = cfg_dict['db_port']
        config_obj.db_user = cfg_dict['db_user']
        config_obj.db_password = cfg_dict['db_password']
        config_obj.db_name = cfg_dict['db_name']
        config_obj.source_table = cfg_dict['source_table']
        config_obj.target_table = cfg_dict['target_table']
        config_obj.batch_size = cfg_dict['batch_size']
        config_obj.record_limit = cfg_dict['record_limit']

        # --- Construct full paths ---
        # Ensure data_dir is absolute or resolve relative to script dir
        if not os.path.isabs(config_obj.data_dir):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            config_obj.data_dir = os.path.join(script_dir, config_obj.data_dir)
            logger.debug(
                "Relative data_dir resolved to absolute path: %s", config_obj.data_dir)

        # Resolve dictionaries_path if relative
        if not os.path.isabs(config_obj.dictionaries_path):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            config_obj.dictionaries_path = os.path.join(
                script_dir, config_obj.dictionaries_path)
            logger.debug(
                "Relative dictionaries_path resolved to absolute path: %s", config_obj.dictionaries_path)

    except KeyError as e:
        print(
            f"Fatal Error: Configuration dictionary missing expected key '{e}'. Exiting.")
        raise SystemExit("Configuration validation failed.")

    # --- Validate directories ---
    try:
        # Check if dictionaries directory exists (but don't create it)
        if not os.path.isdir(config_obj.dictionaries_path):
            logger.warning(
                "Dictionaries directory does not exist or is not a directory: %s", config_obj.dictionaries_path)

    except OSError as e:
        logger.error(
            "OSError accessing required directories: %s", e)

    logger.info("Configuration loaded and processed successfully.")
    return config_obj


# --- Database Handling Logic ---
def create_database_engine(config: Config) -> Any:
    """Creates and returns a database engine."""
    db_url = (
        f"postgresql+psycopg2://{config.db_user}:{config.db_password}@"
        f"{config.db_host}:{config.db_port}/{config.db_name}"
    )
    try:
        engine = create_engine(db_url)
        # Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Database connection established successfully.")
        return engine
    except SQLAlchemyError as e:
        logger.error("Failed to connect to database: %s", e)
        raise SystemExit("Database connection failed.")


def get_unprocessed_records(engine: Any, config: Config) -> List[Tuple[str, str, str]]:
    """
    Retrieves a list of (filing_accessionNumber, textblock_id, readable_text) tuples that haven't been processed yet.
    
    Args:
        engine: SQLAlchemy database engine
        config: Configuration object
    
    Returns:
        List of tuples containing (filing_accessionNumber, textblock_id, readable_text)
    """
    try:
        # Determine the LIMIT clause based on configuration
        limit_clause = ""
        if config.record_limit > 0:
            limit_clause = f"LIMIT {config.record_limit}"
        
        # Query to get unprocessed records using NOT EXISTS (more efficient than LEFT JOIN)
        query = text(f"""
            SELECT f."filing_accessionNumber", f.textblock_id, f.readable_text 
            FROM {config.source_table} f
            WHERE f.readable_text IS NOT NULL
            AND LENGTH(f.readable_text) > 0
            AND NOT EXISTS (
                SELECT 1 FROM {config.target_table} fm 
                WHERE f."filing_accessionNumber" = fm.accession_number 
                AND CAST(f.textblock_id AS VARCHAR) = fm.textblock_id
            )
            ORDER BY f."filing_accessionNumber", f.textblock_id
            {limit_clause}
        """)
        
        with engine.connect() as conn:
            # First, check if target table exists, if not we'll process all records
            try:
                conn.execute(text(f"SELECT 1 FROM {config.target_table} LIMIT 1"))
                table_exists = True
            except SQLAlchemyError:
                table_exists = False
                logger.info("Target table '%s' does not exist yet. Will process all records.", config.target_table)
            
            if not table_exists:
                # Process all records if target table doesn't exist
                query = text(f"""
                    SELECT "filing_accessionNumber", textblock_id, readable_text 
                    FROM {config.source_table}
                    WHERE readable_text IS NOT NULL
                    AND LENGTH(readable_text) > 0
                    ORDER BY "filing_accessionNumber", textblock_id
                    {limit_clause}
                """)
            
            result = conn.execute(query)
            records = [(row[0], row[1], row[2]) for row in result.fetchall()]
            
        logger.info("Found %d unprocessed footnote records.", len(records))
        return records
        
    except SQLAlchemyError as e:
        logger.error("Error querying unprocessed records: %s", e)
        raise SystemExit("Failed to retrieve unprocessed records.")


def create_target_table(engine: Any, config: Config):
    """Creates the target footnotes_metrics table if it doesn't exist."""
    try:
        create_table_sql = text(f"""
            CREATE TABLE IF NOT EXISTS {config.target_table} (
                accession_number VARCHAR,
                textblock_id VARCHAR,
                omitted INTEGER,
                sentence_count INTEGER,
                word_count INTEGER,
                unique_words INTEGER,
                stop_words INTEGER,
                flesch_reading_ease FLOAT,
                smog_index FLOAT,
                gunning_fog FLOAT,
                dale_chall FLOAT,
                blob_polarity FLOAT,
                blob_subjectivity FLOAT,
                vader_neg FLOAT,
                vader_neu FLOAT,
                vader_pos FLOAT,
                vader_compound FLOAT,
                lm_positive INTEGER,
                lm_negative INTEGER,
                lm_uncertainty INTEGER,
                lm_litigious INTEGER,
                lm_constraining INTEGER,
                lm_modal INTEGER,
                lm_weak_modal INTEGER,
                lm_moderate_modal INTEGER,
                lm_strong_modal INTEGER,
                hc INTEGER,
                hc_development INTEGER,
                hc_diversity INTEGER,
                hc_engagement_culture INTEGER,
                hc_health_benefit INTEGER,
                hc_pay INTEGER,
                hc_retention_recruitment INTEGER,
                hc_safety INTEGER,
                hc_talents INTEGER,
                covid INTEGER,
                covid_limit INTEGER,
                forward_looking INTEGER,
                rd_merkley INTEGER,
                steffen_derivatives INTEGER,
                lm_positive_sentence INTEGER,
                lm_negative_sentence INTEGER,
                lm_uncertainty_sentence INTEGER,
                lm_litigious_sentence INTEGER,
                lm_constraining_sentence INTEGER,
                lm_modal_sentence INTEGER,
                lm_weak_modal_sentence INTEGER,
                lm_moderate_modal_sentence INTEGER,
                lm_strong_modal_sentence INTEGER,
                hc_sentence INTEGER,
                hc_development_sentence INTEGER,
                hc_diversity_sentence INTEGER,
                hc_engagement_culture_sentence INTEGER,
                hc_health_benefit_sentence INTEGER,
                hc_pay_sentence INTEGER,
                hc_retention_recruitment_sentence INTEGER,
                hc_safety_sentence INTEGER,
                hc_talents_sentence INTEGER,
                covid_sentence INTEGER,
                covid_limit_sentence INTEGER,
                forward_looking_sentence INTEGER,
                rd_merkley_sentence INTEGER,
                steffen_derivatives_sentence INTEGER,
                PRIMARY KEY (accession_number, textblock_id)
            );
        """)
        
        with engine.connect() as conn:
            conn.execute(create_table_sql)
            conn.commit()
        
        logger.info("Target table '%s' created or already exists.", config.target_table)
    except SQLAlchemyError as e:
        logger.error("Error creating target table '%s': %s", config.target_table, e)
        raise SystemExit("Failed to create target table.")


# --- Worker Function for Multiprocessing ---

# Global variables for worker processes (initialized by init_worker)
worker_nlp_model: Optional[spacy.language.Language] = None
worker_dictionaries: Optional[Dict[str, Set[str]]] = None


def init_worker(nlp_model_ref: spacy.language.Language, dictionaries_ref: Dict[str, Set[str]]):
    """
    Initializer for worker processes. Assigns pre-loaded NLP model and dictionaries
    to global variables within the worker process's memory space.
    """
    global worker_nlp_model, worker_dictionaries
    process_name = multiprocessing.current_process().name
    logger.info("[%s] Initializing worker...", process_name)
    try:
        worker_nlp_model = nlp_model_ref
        worker_dictionaries = dictionaries_ref
        # Suppress potential redundant INFO logs from libraries within workers
        logging.getLogger('spacy').setLevel(logging.WARNING)
        logging.getLogger('textacy').setLevel(logging.WARNING)
        logger.info("[%s] Worker initialization complete.", process_name)
    except Exception as e:
        logger.error("[%s] CRITICAL Error initializing worker: %s",
                     process_name, e, exc_info=True)
        worker_nlp_model = None
        worker_dictionaries = None


def process_footnote_metrics_worker(record: Tuple[str, str, str]) -> Optional[Dict[str, Any]]:
    """
    Worker function executed by each process in the pool. Calculates metrics
    for a single footnote text record using the globally available (within the worker)
    NLP model and dictionaries.

    Args:
        record: Tuple containing (filing_accessionNumber, textblock_id, readable_text)

    Returns:
        A dictionary containing the calculated metrics for the footnote,
        including accession_number and textblock_id. Returns None if processing fails critically.
    """
    process_name = multiprocessing.current_process().name
    filing_accession_number, textblock_id, text_content = record
    logger.debug("[%s] Processing accession: %s, textblock_id: %s", 
                 process_name, filing_accession_number, textblock_id)

    # Critical check: Ensure resources were initialized correctly
    if worker_nlp_model is None:
        logger.error(
            "[%s] NLP model not available in worker for accession: %s, textblock_id: %s. Skipping analysis.", 
            process_name, filing_accession_number, textblock_id)
        return None

    try:
        if not text_content:
            text_content = ' '  # Assign empty string to avoid NoneType issues

        # Analyze Metrics using the main analysis function
        # Pass the worker's global NLP model and dictionaries
        metrics = analyze_text_metrics(
            text_content, worker_nlp_model, worker_dictionaries)

        # Add accession_number and textblock_id to metrics dictionary if analysis returned results
        if metrics:
            metrics['accession_number'] = filing_accession_number
            metrics['textblock_id'] = str(textblock_id)  # Convert to string to match VARCHAR type
            logger.debug("[%s] Successfully calculated metrics for accession: %s, textblock_id: %s",
                         process_name, filing_accession_number, textblock_id)
            return metrics
        else:
            logger.warning(
                "[%s] Metrics analysis returned no results for accession: %s, textblock_id: %s.", 
                process_name, filing_accession_number, textblock_id)
            return None

    except Exception as e:
        logger.error("[%s] Unhandled error processing accession: %s, textblock_id: %s: %s",
                     process_name, filing_accession_number, textblock_id, e, exc_info=True)
        return None


def save_metrics_to_database(engine: Any, config: Config, metrics_list: List[Dict[str, Any]]):
    """
    Saves a batch of metrics to the database with duplicate handling.
    
    Args:
        engine: SQLAlchemy database engine
        config: Configuration object
        metrics_list: List of metrics dictionaries to save
    """
    if not metrics_list:
        return
    
    try:
        # Normalize all column names to lowercase to match PostgreSQL table schema
        normalized_metrics = []
        for metrics in metrics_list:
            normalized_metrics.append({key.lower(): value for key, value in metrics.items()})
        
        df = pd.DataFrame(normalized_metrics)
        
        # Use a custom insert with ON CONFLICT DO NOTHING to handle duplicates
        with engine.connect() as conn:
            # Get column names from DataFrame
            columns = list(df.columns)
            placeholders = ', '.join([f':{col}' for col in columns])  # Fixed: use :column instead of %(column)s
            columns_str = ', '.join(columns)
            
            # Create INSERT statement with ON CONFLICT clause
            insert_sql = f"""
                INSERT INTO {config.target_table} ({columns_str})
                VALUES ({placeholders})
                ON CONFLICT (accession_number, textblock_id) DO NOTHING
            """
            
            # Convert DataFrame to list of dictionaries
            records = df.to_dict('records')
            
            # Execute the insert with conflict handling
            for record in records:
                conn.execute(text(insert_sql), record)
            
            conn.commit()
            
        
    except SQLAlchemyError as e:
        logger.error("Error saving metrics to database: %s", e)
        raise


# --- Main Execution Function ---
def main():
    """Main function to orchestrate the footnotes metrics calculation process."""
    script_start_time = time.time()

    # --- Configuration and Logging Setup ---
    try:
        cfg = process_config()  # Load config; raises SystemExit on failure
    except SystemExit:
        return  # Stop if config loading failed

    # Setup logging after config is loaded and paths are resolved
    setup_logging(DEFAULT_LOG_DIR, DEFAULT_LOG_FILENAME, cfg.log_level)

    logger.info("=" * 30 + " Footnotes Metrics Script Started " + "=" * 30)
    logger.info("Configuration Details:")
    logger.info("  - Data Directory: %s", cfg.data_dir)
    logger.info("  - Log Level: %s", cfg.log_level)
    logger.info("  - Max Workers: %s",
                cfg.max_workers if cfg.max_workers else "Default (CPU Count)")
    logger.info("  - Database Host: %s", cfg.db_host)
    logger.info("  - Database Name: %s", cfg.db_name)
    logger.info("  - Source Table: %s", cfg.source_table)
    logger.info("  - Target Table: %s", cfg.target_table)
    logger.info("  - Batch Size: %d", cfg.batch_size)
    logger.info("  - Record Limit: %s", "All Records" if cfg.record_limit <= 0 else f"{cfg.record_limit:,}")
    logger.info("  - Dictionaries Path: %s", cfg.dictionaries_path)
    logger.info("-" * (62 + len(" Footnotes Metrics Script Started ")))

    # --- Database Setup ---
    engine = create_database_engine(cfg)
    create_target_table(engine, cfg)

    # --- Load Resources ---
    # Load NLP model ONCE in the main process
    nlp_model_name = 'en_core_web_sm'
    try:
        main_nlp_model = load_nlp_model(nlp_model_name)
    except OSError:
        print("Acquiring the 'en_core_web_sm' language model for spaCy...")
        try:
            spacy.cli.download("en_core_web_sm")
            main_nlp_model = load_nlp_model(nlp_model_name)
            print("Language model acquired successfully.")
        except Exception as e:
            print(f"Fatal Error: Failed to download or load spaCy model 'en_core_web_sm'. Error: {e}")
            raise SystemExit("NLP model loading failed.")

    # Load dictionaries
    main_dictionaries = {}
    if os.path.isdir(cfg.dictionaries_path):
        try:
            main_dictionaries = load_dictionaries_from_path(cfg.dictionaries_path)
            logger.info("Successfully loaded %d dictionaries from %s",
                        len(main_dictionaries), cfg.dictionaries_path)
        except Exception as e:
            logger.error("Failed to load dictionaries from %s: %s. Dictionary analysis will be skipped.",
                         cfg.dictionaries_path, e, exc_info=True)
    else:
        logger.warning(
            "Dictionaries path '%s' is not a valid directory. Skipping dictionary loading.", cfg.dictionaries_path)

    # Get list of records to process
    records_to_process = get_unprocessed_records(engine, cfg)
    total_records = len(records_to_process)

    if total_records == 0:
        logger.info("No new footnote records require processing.")
        total_duration = time.time() - script_start_time
        logger.info("Total execution time: %.2f seconds", total_duration)
        logger.info("=" * 30 + " Footnotes Metrics Script Finished " + "=" * 30)
        return

    # --- Multiprocessing Execution ---
    logger.info("Starting metrics calculation for %d footnote records using up to %s workers.",
                total_records, cfg.max_workers if cfg.max_workers else os.cpu_count())

    processed_count = 0
    failed_count = 0
    batch_metrics = []

    # Use ProcessPoolExecutor for CPU-bound NLP tasks
    with ProcessPoolExecutor(max_workers=cfg.max_workers, initializer=init_worker, 
                           initargs=(main_nlp_model, main_dictionaries)) as executor:
        # Submit tasks
        futures = {executor.submit(process_footnote_metrics_worker, record): record 
                  for record in records_to_process}

        # Process completed tasks as they finish
        try:
            for future in tqdm(as_completed(futures), total=total_records, 
                             desc="Processing Footnotes", unit="record"):
                record = futures[future]
                filing_accession_number = record[0]
                textblock_id = record[1]
                
                try:
                    result = future.result()

                    if result and isinstance(result, dict):
                        batch_metrics.append(result)
                        processed_count += 1
                        logger.debug("Successfully processed accession: %s, textblock_id: %s", 
                                   filing_accession_number, textblock_id)
                        
                        # Save batch when it reaches the configured size
                        if len(batch_metrics) >= cfg.batch_size:
                            save_metrics_to_database(engine, cfg, batch_metrics)
                            batch_metrics = []  # Clear the batch
                    else:
                        logger.warning("Worker failed processing accession: %s, textblock_id: %s. Result was: %s", 
                                     filing_accession_number, textblock_id, result)
                        failed_count += 1

                except Exception as future_exc:
                    logger.error("Task for accession: %s, textblock_id: %s generated an exception: %s", 
                               filing_accession_number, textblock_id, future_exc, exc_info=False)
                    failed_count += 1

        except KeyboardInterrupt:
            logger.warning(
                "Processing interrupted by user (KeyboardInterrupt). Results processed so far have been saved.")
        except Exception as pool_exc:
            logger.critical(
                "An unexpected error occurred in the process pool management: %s", 
                pool_exc, exc_info=True)

    # Save any remaining metrics in the final batch
    if batch_metrics:
        save_metrics_to_database(engine, cfg, batch_metrics)

    # --- Final Summary ---
    logger.info("-" * (62 + len(" Footnotes Metrics Script Started ")))
    logger.info("Processing Summary:")
    logger.info("  - Records processed and saved successfully: %d", processed_count)
    logger.info("  - Records failed during processing or saving: %d", failed_count)
    total_duration = time.time() - script_start_time
    logger.info("Total execution time: %.2f seconds", total_duration)
    logger.info("Metrics data saved in table: %s", cfg.target_table)
    logger.info("=" * 30 + " Footnotes Metrics Script Finished " + "=" * 30)


# --- Script Entry Point ---
if __name__ == "__main__":
    main()
