# -*- coding: utf-8 -*-
"""
Script to calculate text metrics for extracted EDGAR filing items.

This script processes text files extracted from EDGAR filings (typically by step2_extract.py),
calculates various linguistic and sentiment metrics for each item, filters based on
a submissions index, and saves the results incrementally to a CSV file (edgar_metrics.csv).

It leverages multiprocessing to accelerate the processing of individual files and saves
progress after each file to allow for resumption after interruptions. Dictionaries are
loaded once to improve performance. Configuration is loaded from 'config.ini'.
"""

import configparser
import csv
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob
from typing import Any, Dict, List, Optional, Set

import pandas as pd
import spacy 
from tqdm import tqdm

# Necessary for multiprocessing support, especially on Windows when frozen
import multiprocessing
multiprocessing.freeze_support()

from functions.metrics_items import analyze_text_metrics, load_dictionaries_from_path, load_nlp_model


# --- Global Constants and Configuration ---
CONFIG_FILE: str = "config.ini"
DEFAULT_LOG_DIR: str = 'logs'  # Log directory relative to script location
DEFAULT_LOG_FILENAME: str = 'step3_metrics.log'  # Log Filename
DEFAULT_METRICS_DIR: str = 'metrics' # Default directory for metrics output, relative to data_dir
DEFAULT_METRICS_FILENAME: str = 'edgar_metrics.csv'  # Output CSV filename
DEFAULT_INDEX_FILENAME: str = 'submissions_index.idx' # Default index file (expected to be in data_dir/index/)
DEFAULT_DICTIONARIES_PATH: str = 'dictionaries' # Path to dictionaries relative to script location

DEFAULT_MAX_WORKERS: Optional[int] = None  # Default to None for auto-detection

# Global variable to store submissions index for joining with metrics
submissions_index_df: Optional[pd.DataFrame] = None

# --- Logger Setup ---
logger = logging.getLogger(__name__)

# --- Configuration Class ---
class Config:
    """Holds configuration values loaded from config.ini."""
    data_dir: str
    log_level: str
    max_workers: Optional[int]
    metrics_filename: str  # Full path will be constructed later
    index_filename: str  # Full path will be constructed later
    dictionaries_path: str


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
        log_filepath = None  # Ensure file logging is skipped if dir creation fails
        log_mode = 'w'  # Fallback mode, though handler won't be added

    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    root_logger = logging.getLogger()

    # Clear existing handlers cautiously - might remove handlers from other libraries if run interactively
    # If run as a standalone script, clearing is generally safe.
    # Consider checking if handlers already exist before clearing if necessary.
    if root_logger.hasHandlers():
        # logger.info("Clearing existing logging handlers.") # Optional: Log if clearing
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
            log_filepath = "Failed"  # Update status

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
        # This should not happen if console handler is always added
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
        if 'settings' in config_parser:
            cfg_section = config_parser['settings']
            config_dict = {
                # Default relative to script
                'data_dir': cfg_section.get('data_dir', "./data"),
                'log_level': cfg_section.get('log_level', "INFO").upper(),
                'dictionaries_path': cfg_section.get('dictionaries_path', DEFAULT_DICTIONARIES_PATH),
                # Add other necessary fields from config
            }
            # Max Workers with validation
            try:
                max_workers_str = cfg_section.get('max_workers')
                if max_workers_str:
                    max_workers_val = int(max_workers_str)
                    # Use default if invalid value provided
                    config_dict['max_workers'] = max_workers_val if max_workers_val > 0 else DEFAULT_MAX_WORKERS
                else:  # Key exists but is empty
                    config_dict['max_workers'] = DEFAULT_MAX_WORKERS
            except ValueError:  # Non-integer value
                logger.warning(
                    "Invalid non-integer value for 'max_workers' in config. Using default (%s).", DEFAULT_MAX_WORKERS)
                config_dict['max_workers'] = DEFAULT_MAX_WORKERS
            except KeyError:  # Key doesn't exist
                config_dict['max_workers'] = DEFAULT_MAX_WORKERS


            return config_dict
        else:
            logger.error(
                "Configuration file '%s' lacks the required [settings] section.", config_path)
            return None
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

        # --- Construct full paths ---
        # Ensure data_dir is absolute or resolve relative to script dir
        if not os.path.isabs(config_obj.data_dir):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            config_obj.data_dir = os.path.join(script_dir, config_obj.data_dir)
            logger.debug(
                "Relative data_dir resolved to absolute path: %s", config_obj.data_dir)

        # Construct full paths for metrics and index files relative to data_dir
        metrics_dir_path = os.path.join(
            config_obj.data_dir, DEFAULT_METRICS_DIR)
        config_obj.metrics_filename = os.path.join(
            metrics_dir_path, DEFAULT_METRICS_FILENAME)
        # Assuming index is in data_dir/index
        index_dir_path = os.path.join(config_obj.data_dir, 'index')
        config_obj.index_filename = os.path.join(
            index_dir_path, DEFAULT_INDEX_FILENAME)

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
        # Ensure the base data directory exists
        os.makedirs(config_obj.data_dir, exist_ok=True)
        logger.debug("Ensured base data directory exists: %s",
                     config_obj.data_dir)

        # Ensure the metrics output directory exists
        os.makedirs(os.path.dirname(
            config_obj.metrics_filename), exist_ok=True)
        logger.debug("Ensured metrics output directory exists: %s",
                     os.path.dirname(config_obj.metrics_filename))

        # Check if dictionaries directory exists (but don't create it)
        if not os.path.isdir(config_obj.dictionaries_path):
            logger.warning(
                "Dictionaries directory does not exist or is not a directory: %s", config_obj.dictionaries_path)
            # Decide if this is fatal or just a warning affecting dictionary loading

    except OSError as e:
        # Log error but potentially allow continuation depending on severity
        logger.error(
            "OSError accessing or creating required directories: %s", e)
        # Consider raising SystemExit if data_dir or metrics_dir are critical and failed

    logger.info("Configuration loaded and processed successfully.")
    return config_obj

# --- File Processing Logic ---


def return_items_to_process(data_dir: str, metrics_file_path: str, index_file_path: str) -> List[str]:
    """
    Identifies extracted item files that need metric processing.

    Checks each file's accession_number and item_id combination against existing
    entries in the metrics file to avoid duplicate calculations. Also loads
    the submissions index for later joining with metrics results.

    Args:
        data_dir: Base directory for extracted items (e.g., data_dir/extract/*/*/*/*.txt).
        metrics_file_path: Path to the CSV file storing calculated metrics.
        index_file_path: Path to the submissions index file.

    Returns:
        A list of file paths for items requiring metric processing.
    """
    # 1. Find all potential extracted text files
    extract_search_pattern = os.path.join(
        data_dir, 'extract', '*', '*', '*', '*.txt')
    logger.info("Searching for extracted item files using pattern: %s",
                extract_search_pattern)
    all_extracted_files = [file.replace(
        '\\', '/') for file in glob(extract_search_pattern, recursive=True)]
    logger.info("Found %d total potentially relevant extracted item files.", len(
        all_extracted_files))
    
    # 2. Load the submissions index file for later joining with metrics
    global submissions_index_df
    submissions_index_df = None
    if os.path.exists(index_file_path):
        try:
            submissions_index_df = pd.read_csv(
                index_file_path, 
                dtype={'accession_number': str},
                low_memory=False
            )
            logger.info("Loaded submissions index with %d entries from %s", 
                       len(submissions_index_df), index_file_path)
        except Exception as e:
            logger.error("Failed to load submissions index from %s: %s", 
                         index_file_path, e, exc_info=True)
    else:
        logger.warning("Submissions index file %s not found. Cannot join index data with metrics.", 
                      index_file_path)

    # 3. Load processed items from the metrics file as (accession_number, item_number) combinations
    processed_items = set()
    if os.path.exists(metrics_file_path):
        try:
            # Load both accession_number and item_number for fine-grained filtering
            metrics_df = pd.read_csv(metrics_file_path, usecols=[
                                     'accession_number', 'item_number'], 
                                     low_memory=False, 
                                     dtype={'accession_number': str, 'item_number': str})
            
            # Create tuples of (accession_number, item_number) for each processed entry
            for _, row in metrics_df.iterrows():
                if pd.notnull(row['accession_number']) and pd.notnull(row['item_number']):
                    processed_items.add((row['accession_number'], row['item_number']))
            
            logger.info("Loaded %d unique processed item entries from metrics file: %s.", 
                       len(processed_items), metrics_file_path)
        except FileNotFoundError:  # Should not happen if path exists, but safety check
            logger.info(
                "Metrics file %s seems to have disappeared after check. Assuming no items processed.", metrics_file_path)
        except ValueError as e:
            logger.warning(
                "Error reading existing metrics file %s (potentially empty, missing columns, or wrong format): %s. Assuming no items processed.", metrics_file_path, e)
        except Exception as e:
            logger.error("Unexpected error reading metrics file %s: %s. Assuming no items processed.",
                         metrics_file_path, e, exc_info=True)
    else:
        logger.info(
            "Metrics file %s does not exist. Will process all items found.", metrics_file_path)

    # 4. Filter the list of files based on whether metrics already exist
    items_to_process = []
    skipped_count_processed = 0
    skipped_count_error = 0

    for file_path in all_extracted_files:
        try:
            # Extract metadata from path
            path_parts = file_path.replace('\\', '/').split('/')
            accession_number = os.path.splitext(os.path.basename(file_path))[0]
            
            # Extract item_id from path - assuming path structure like /extract/form_type/item_id/year/accno.txt
            item_id = "unknown"
            if len(path_parts) >= 5:
                item_id = path_parts[-3]  # Example: 'item1', 'part-1-item2'
            
            # Check if this specific (accession_number, item_id) combination has already been processed
            if (accession_number, item_id) in processed_items:
                skipped_count_processed += 1
                continue

            # If not already processed, add to list
            items_to_process.append(file_path)

        except Exception as e:
            logger.warning(
                "Could not extract metadata or process file path '%s': %s. Skipping.", file_path, e)
            skipped_count_error += 1

    logger.info("Filtering Summary:")
    logger.info(" - Skipped %d items already processed (found in metrics file).",
                skipped_count_processed)
    if skipped_count_error > 0:
        logger.warning(
            " - Skipped %d items due to path processing errors.", skipped_count_error)
    logger.info("Identified %d items to process for metrics.",
                len(items_to_process))

    return items_to_process


# --- Worker Function for Multiprocessing ---

# Global variables for worker processes (initialized by init_worker)
# Type hint requires spacy import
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
        # Log error but allow worker to potentially start (analysis might fail later)
        logger.error("[%s] CRITICAL Error initializing worker: %s",
                     process_name, e, exc_info=True)
        worker_nlp_model = None  # Ensure model is None if init failed
        worker_dictionaries = None


def process_item_metrics_worker(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Worker function executed by each process in the pool. Calculates metrics
    for a single item file using the globally available (within the worker)
    NLP model and dictionaries.

    Args:
        file_path: Path to the extracted item text file.

    Returns:
        A dictionary containing the calculated metrics for the item,
        including accession_number and item_id extracted from the path.
        Returns None if processing fails critically (e.g., model not loaded, file read error).
    """
    process_name = multiprocessing.current_process().name
    logger.debug("[%s] Processing file: %s", process_name,
                 os.path.basename(file_path))

    # Critical check: Ensure resources were initialized correctly
    if worker_nlp_model is None:
        logger.error(
            "[%s] NLP model not available in worker for file %s. Skipping analysis.", process_name, file_path)
        return None
    # Dictionaries might be None/empty if loading failed, analysis function should handle this
    # if worker_dictionaries is None:
    #     logger.warning("[%s] Dictionaries not available in worker for file %s.", process_name, file_path)

    try:
        # 1. Read File Content
        with open(file_path, 'r', encoding='utf-8') as f:
            text_content = f.read()  # Read the already extracted plain text

        if not text_content:
            text_content = ' '  # Assign empty string to avoid NoneType issues

        # 2. Extract Metadata from Path
        # Assumes path structure: .../extract/[form_type]/[item_id]/[year]/[accession_number].txt
        path_parts = file_path.replace('\\', '/').split('/')
        accession_number: Optional[str] = None
        item_id: Optional[str] = None

        try:
            if len(path_parts) >= 5:
                accession_number = os.path.splitext(path_parts[-1])[0]
                item_id = path_parts[-3]  # Example: 'item1', 'part-1-item2'
            else:  # Fallback if path structure is unexpected
                logger.warning(
                    "[%s] Unexpected path structure for %s. Extracting only accession number.", process_name, file_path)
                accession_number = os.path.splitext(
                    os.path.basename(file_path))[0]
                item_id = "UNKNOWN"  # Assign default or handle differently
        except IndexError:
            logger.error(
                "[%s] IndexError parsing path components for %s.", process_name, file_path)
            return None  # Fail if basic metadata cannot be extracted

        # 3. Analyze Metrics using the main analysis function
        # Pass the worker's global NLP model and dictionaries
        metrics = analyze_text_metrics(
            text_content, worker_nlp_model, worker_dictionaries)

        # 4. Add Metadata to Metrics Dictionary if analysis returned results
        if metrics:  # Only add metadata if metrics calculation succeeded somewhat
            metrics['accession_number'] = accession_number
            metrics['item_number'] = item_id
            logger.debug("[%s] Successfully calculated metrics for %s",
                         process_name, accession_number)
            return metrics
        else:  # analysis_text_metrics returned empty dict or None
            logger.warning(
                "[%s] Metrics analysis returned no results for %s.", process_name, accession_number)
            # Optionally return metadata only? Or None? Returning None.
            return None

    except FileNotFoundError:
        logger.error("[%s] File not found by worker: %s",
                     process_name, file_path)
        return None
    except Exception as e:
        # Catch any other unexpected error during this specific file's processing
        logger.error("[%s] Unhandled error processing file %s: %s",
                     process_name, os.path.basename(file_path), e, exc_info=True)
        return None  # Signal failure for this file


# --- Main Execution Function ---
def main():
    """Main function to orchestrate the metrics calculation process."""
    script_start_time = time.time()

    # --- Configuration and Logging Setup ---
    try:
        cfg = process_config()  # Load config; raises SystemExit on failure
    except SystemExit:
        return  # Stop if config loading failed

    # Setup logging after config is loaded and paths are resolved
    setup_logging(DEFAULT_LOG_DIR, DEFAULT_LOG_FILENAME, cfg.log_level)

    logger.info("=" * 30 + " Script Execution Started " + "=" * 30)
    logger.info("Configuration Details:")
    logger.info("  - Data Directory: %s", cfg.data_dir)
    logger.info("  - Log Level: %s", cfg.log_level)
    logger.info("  - Max Workers: %s",
                cfg.max_workers if cfg.max_workers else "Default (CPU Count)")
    logger.info("  - Metrics Output File: %s", cfg.metrics_filename)
    logger.info("  - Submissions Index File: %s", cfg.index_filename)
    logger.info("  - Dictionaries Path: %s", cfg.dictionaries_path)
    # Adjust separator length
    logger.info("-" * (62 + len(" Script Execution Started ")))

    # --- Preparation ---
    # Determine if metrics file exists BEFORE processing starts (for header writing logic)
    metrics_file_exists = os.path.exists(cfg.metrics_filename)
    logger.info("Existing metrics file found: %s", metrics_file_exists)

    # Load NLP model ONCE in the main process
    nlp_model_name = 'en_core_web_sm'  # Or get from config if needed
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
        
           
           
    main_dictionaries = {}
    if os.path.isdir(cfg.dictionaries_path):
        try:
            main_dictionaries = load_dictionaries_from_path(
                cfg.dictionaries_path)
            logger.info("Successfully loaded %d dictionaries from %s",
                        len(main_dictionaries), cfg.dictionaries_path)
        except Exception as e:
            logger.error("Failed to load dictionaries from %s: %s. Dictionary analysis will be skipped.",
                         cfg.dictionaries_path, e, exc_info=True)
            # Continue without dictionaries
    else:
        logger.warning(
            "Dictionaries path '%s' is not a valid directory. Skipping dictionary loading.", cfg.dictionaries_path)

    # Get list of files to process (filtered by index and existing metrics)
    items_to_process = return_items_to_process(
        cfg.data_dir, cfg.metrics_filename, cfg.index_filename)
    total_items = len(items_to_process)

    if total_items == 0:
        logger.info(
            "No new items require processing based on index and existing metrics.")
        total_duration = time.time() - script_start_time
        logger.info("Total execution time: %.2f seconds", total_duration)
        logger.info("=" * 30 + " Script Execution Finished " + "=" * 30)
        return

    # --- Multiprocessing Execution ---
    logger.info("Starting metrics calculation for %d items using up to %s workers.",
                total_items, cfg.max_workers if cfg.max_workers else os.cpu_count())

    processed_count = 0
    failed_count = 0
    # If file exists, assume header is already there
    header_written = metrics_file_exists

    # Use ProcessPoolExecutor for CPU-bound NLP tasks
    # Pass the pre-loaded model and dictionaries to the worker initializer
    with ProcessPoolExecutor(max_workers=cfg.max_workers, initializer=init_worker, initargs=(main_nlp_model, main_dictionaries)) as executor:
        # Submit tasks
        futures = {executor.submit(
            process_item_metrics_worker, item_path): item_path for item_path in items_to_process}

        # Process completed tasks as they finish and save results incrementally
        try:
            for future in tqdm(as_completed(futures), total=total_items, desc="Processing Items", unit="file"):
                item_path = futures[future]  # Get original path for context
                try:
                    result = future.result()  # Get result or raise exception from worker

                    if result and isinstance(result, dict):
                        # --- Save successful result immediately ---
                        try:
                            # Create DataFrame with 1 row
                            df_result = pd.DataFrame([result])
                            
                            # Join with submissions index if available
                            global submissions_index_df
                            index_columns = []
                            if submissions_index_df is not None:
                                accession_number = result.get('accession_number')
                                if accession_number:
                                    index_row = submissions_index_df[submissions_index_df['accession_number'] == accession_number]
                                    
                                    if not index_row.empty:
                                        # Join all columns from submission index except accession_number (already in result)
                                        index_columns = [col for col in index_row.columns if col != 'accession_number']
                                        for col in index_columns:
                                            df_result[col] = index_row[col].values[0]
                                
                                # Reorder columns: accession_number, item_number, submission_index columns, metrics columns
                                metrics_columns = [col for col in df_result.columns if col not in ['accession_number', 'item_number'] + index_columns]
                                ordered_columns = ['accession_number', 'item_number'] + index_columns + metrics_columns
                                df_result = df_result[ordered_columns]
                                
                                # Append to CSV, write header only if needed
                                df_result.to_csv(
                                    cfg.metrics_filename,
                                    mode='a',  # Append mode
                                    header=not header_written,  # Write header if not already written
                                    index=False,
                                    encoding='utf-8',
                                    quoting=csv.QUOTE_MINIMAL
                                )
                            header_written = True  # Mark header as written after the first successful write
                            processed_count += 1
                            logger.debug("Appended metrics for %s", result.get(
                                'accession_number', 'UNKNOWN'))
                        except Exception as write_e:
                            logger.error(
                                "Failed to write metrics to CSV for %s: %s", item_path, write_e, exc_info=True)
                            failed_count += 1  # Count write failures
                            # Consider how to handle write failures - retry? log and skip?
                    else:
                        # Worker returned None or unexpected type, indicating failure
                        logger.warning("Worker failed processing file: %s. Result was: %s", os.path.basename(
                            item_path), result)
                        failed_count += 1

                except Exception as future_exc:
                    # Exception occurred within the worker process execution itself
                    logger.error("Task for file %s generated an exception: %s", os.path.basename(
                        item_path), future_exc, exc_info=False)
                    failed_count += 1

        except KeyboardInterrupt:
            logger.warning(
                "Processing interrupted by user (KeyboardInterrupt). Results processed so far have been saved.")
            # Allow the 'with' block to exit gracefully, shutting down the executor
        except Exception as pool_exc:
            logger.critical(
                "An unexpected error occurred in the process pool management: %s", pool_exc, exc_info=True)
            # Execution will likely terminate here or in the finally block

    # --- Final Summary ---
    # Separator line
    logger.info("-" * (62 + len(" Script Execution Started ")))
    logger.info("Processing Summary:")
    logger.info("  - Items processed and saved successfully: %d",
                processed_count)
    logger.info("  - Items failed during processing or saving: %d", failed_count)
    total_duration = time.time() - script_start_time
    logger.info("Total execution time: %.2f seconds", total_duration)
    logger.info("Metrics data saved in: %s", cfg.metrics_filename)
    logger.info("=" * 30 + " Script Execution Finished " + "=" * 30)


# --- Script Entry Point ---
if __name__ == "__main__":
    # This ensures main() runs only when script is executed directly
    main()
