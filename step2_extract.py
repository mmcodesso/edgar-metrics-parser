# -*- coding: utf-8 -*-
"""
This script concurrently extracts specified items from EDGAR filing documents using asyncio.

It processes a list of local filing files, identifies and extracts designated sections
(e.g., Item 1, Item 1A, Item 7 from 10-K forms; Part 1 Item 2, Part 2 Item 1a from 10-Q forms),
and persists the extracted textual content into separate files within an organized directory structure.

The script employs the asyncio library to manage concurrent file processing operations,
thereby achieving significant performance improvements over sequential execution methodologies.

Args:
    data_dir (str): Specifies the root directory containing the EDGAR filing documents
                    structured by form type and year (e.g., data_dir/forms/10-K/2025/).

Returns:
    None: The script performs file I/O operations and does not return any value.
"""

import asyncio
import configparser
import os
import logging
import warnings  # Import the warnings module
from glob import glob
from datetime import date
from typing import List, Tuple, Dict, Any, Optional

from tqdm.asyncio import tqdm as async_tqdm  # Use asyncio-compatible tqdm
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning  # Import the specific warning

from functions.extract_items_10k import extract_all_items_10k
from functions.extract_items_10q import extract_all_items_10q

# --- Suppress BeautifulSoup XMLParsedAsHTMLWarning ---
# This filter prevents warnings when BeautifulSoup's HTML parser encounters XML-like documents.
# Use this if you are intentionally using the HTML parser for such documents.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
# --- End Warning Suppression ---


# --- Global Constants and Configuration ---
CONFIG_FILE: str = "config.ini"
DEFAULT_LOG_DIR: str = 'logs'
DEFAULT_LOG_FILENAME: str = 'step2_extract.log'
DEFAULT_MAX_WORKERS: int = 12  # Default concurrency limit

# --- Logger Setup ---
# Initialize the logger for this module.
# Using getLogger ensures that the same logger instance is used throughout the module.
logger = logging.getLogger(__name__)


class Config:
    """
    A data class encapsulating configuration parameters loaded from the configuration file.

    Attributes are dynamically assigned during the `process_config` execution based on
    values retrieved from 'config.ini'. Includes runtime flags not persisted in the file.
    """
    # Explicitly define expected attributes for clarity and potential type hinting support
    email: str
    company: str
    data_dir: str
    start_date: str  # Note: start/end dates are not used in this script but kept for consistency if config is shared
    end_date: str   # Note: start/end dates are not used in this script but kept for consistency if config is shared
    # Note: form_type is not used directly for filtering input files in this version, but kept
    form_type: List[str]
    last_update: str
    overwrite: bool  # Note: overwrite flag is not used in this script's logic, but kept
    num_doc: int    # Note: num_doc limit is not applied in this script's logic, but kept
    log_level: str
    max_workers: int  # Added configuration for concurrency limit
    force_update: bool = False  # Runtime flag, defaults to False

# --- Logging Configuration Function ---


def setup_logging(log_dir: str, log_filename: str, level: str):
    """
    Configures the application's logging mechanism to direct output streams.

    Establishes handlers for logging messages to both a designated file and the console.
    Prior to adding new handlers, it clears any pre-existing handlers attached to the
    root logger to prevent duplicate log entries.

    Args:
        log_dir (str): The directory path designated for log file storage. The directory
                       will be created if it does not currently exist.
        log_filename (str): The filename for the log file (e.g., 'step2-extract.log').
        level (str): The minimum severity level for messages to be logged (e.g., 'INFO', 'DEBUG').
                     Input is case-insensitive. Defaults to INFO if an invalid level is provided.
    """
    # Determine the logging level object from the string representation.
    log_level = getattr(logging, level.upper(), logging.INFO)
    log_filepath = None  # Initialize log_filepath

    # Ensure the log directory exists.
    try:
        os.makedirs(log_dir, exist_ok=True)
        log_filepath = os.path.join(log_dir, log_filename)
    except OSError as e:
        # Use print as logging might not be fully configured if directory creation fails.
        print(
            f"Error: Unable to create log directory {log_dir}: {e}. Log file generation may fail.")
        # Proceeding execution, file logging might fail later.

    # Define the standard format for log messages.
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # Obtain the root logger instance and remove existing handlers.
    root_logger = logging.getLogger()
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # Configure File Handler: Directs log messages to the specified file.
    if log_filepath:  # Only add file handler if path was successfully determined
        try:
            file_handler = logging.FileHandler(
                log_filepath, encoding='utf-8', mode='a')  # Append mode
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except OSError as e:
            # Use print as a fallback if file handler setup encounters an error.
            print(
                f"Error: Failed to establish file logging to {log_filepath}: {e}")
            # Execution continues without file logging if setup fails.

    # Configure Console Handler: Directs log messages to standard output (console).
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
 
    # Set the minimum logging level for the root logger.
    root_logger.setLevel(log_level)

    # Log the status of the logging configuration process.
    if root_logger.hasHandlers():
        log_file_status = log_filepath if 'file_handler' in locals() and isinstance(
            file_handler, logging.FileHandler) else "Not Created/Failed"
        logger.info("Logging initialized. Level: %s. Output File: %s",
                    level.upper(), log_file_status)
    else:
        # This case should ideally not be reached if console handler is always added.
        print(
            f"Critical Error: Logging setup failed. No handlers could be added. Level requested: {level.upper()}")


# --- Configuration File Handling ---
def load_config() -> Optional[Dict[str, Any]]:
    """
    Loads configuration parameters from the designated `config.ini` file.

    Parses the [settings] section within the configuration file. Returns None if
    the file is absent, structurally invalid, or lacks the required [settings] section.

    Returns:
        Optional[dict]: A dictionary containing the configuration parameters upon successful
                        parsing. Keys include 'email', 'company', 'data_dir', 'start_date',
                        'end_date', 'form_type' (as a list), 'last_update',
                        'overwrite' (boolean), 'num_doc' (integer), 'log_level', and 'max_workers'.
                        Returns None if parsing fails or the file is inadequate.
    """
    config_parser = configparser.ConfigParser()
    if not os.path.exists(CONFIG_FILE):
        print(f"Configuration file '{CONFIG_FILE}' not found.")
        return None  # Indicate config file absence

    try:
        config_parser.read(CONFIG_FILE, encoding='utf-8')
        if 'settings' in config_parser:
            cfg_section = config_parser['settings']

            # Safely retrieve values, providing defaults where appropriate.
            form_type_str = cfg_section.get(
                'form_type', "10-K,10-Q")  # Default if missing
            # Split, strip whitespace, and filter empty strings for form types.
            form_types = [ft.strip()
                          for ft in form_type_str.split(',') if ft.strip()]

            # Parse integer values with error handling and defaults.
            try:
                num_doc_val = cfg_section.getint(
                    'num_doc', -1)  # Default: -1 (no limit)
            except ValueError:
                logger.warning(
                    "Invalid non-integer value for 'num_doc' in config.ini. Applying default (-1: no limit).")
                num_doc_val = -1

            try:
                max_workers_val = cfg_section.getint(
                    'max_workers', DEFAULT_MAX_WORKERS)
                if max_workers_val <= 0:
                    logger.warning(
                        "Invalid value for 'max_workers' (must be > 0). Applying default (%d).", DEFAULT_MAX_WORKERS)
                    max_workers_val = DEFAULT_MAX_WORKERS
            except ValueError:
                logger.warning(
                    "Invalid non-integer value for 'max_workers' in config.ini. Applying default (%d).", DEFAULT_MAX_WORKERS)
                max_workers_val = DEFAULT_MAX_WORKERS

            # Construct the configuration dictionary.
            return {
                'email': cfg_section.get('email', "your.email@example.com"),
                'company': cfg_section.get('company', "Your Company Name"),
                # Default data directory
                'data_dir': cfg_section.get('data_dir', "./data"),
                'start_date': cfg_section.get('start_date', date.min.strftime("%Y-%m-%d")),
                'end_date': cfg_section.get('end_date', date.today().strftime("%Y-%m-%d")),
                'form_type': form_types,
                'last_update': cfg_section.get('last_update', date.min.strftime("%Y-%m-%d")),
                # Default: False
                'overwrite': cfg_section.getboolean('overwrite', False),
                'num_doc': num_doc_val,
                # Default: INFO
                'log_level': cfg_section.get('log_level', "INFO").upper(),
                'max_workers': max_workers_val
            }
        else:
            # Log warning if the config file exists but lacks the necessary section.
            logger.warning(
                "Configuration file '%s' is present but lacks the required [settings] section.", CONFIG_FILE)
            return None  # Indicate invalid structure
    except configparser.Error as e:
        logger.error(
            "Error encountered while parsing configuration file '%s': %s", CONFIG_FILE, e)
        return None  # Indicate parsing failure
    except Exception as e:
        logger.error("An unexpected error occurred during configuration file reading '%s': %s",
                     CONFIG_FILE, e, exc_info=True)
        return None  # Indicate unexpected failure


def process_config() -> Config:
    """
    Manages the retrieval and validation of configuration settings.

    Attempts to load configuration parameters from `config.ini`. If loading fails
    (file not found, invalid format), it logs an error and terminates execution,
    as configuration is essential for operation. If successful, it populates and
    returns a Config object.

    Returns:
        Config: A Config object populated with validated configuration values.

    Raises:
        SystemExit: If the configuration cannot be loaded, preventing script execution.
    """
    config_obj = Config()  # Instantiate the Config object
    cfg_dict = load_config()  # Attempt to load configuration from file

    if cfg_dict is None:
        # Configuration is critical; exit if it cannot be loaded.
        logger.critical(
            "Fatal Error: Configuration loading failed. Please ensure '%s' exists and is correctly formatted.", CONFIG_FILE)
        # Use print as a fallback if logging itself failed early
        print(
            f"Fatal Error: Configuration loading failed from '{CONFIG_FILE}'. Exiting.")
        # Terminate script execution
        raise SystemExit("Configuration load failed.")

    # Populate the Config object attributes from the loaded dictionary.
    try:
        config_obj.email = cfg_dict['email']
        config_obj.company = cfg_dict['company']
        config_obj.data_dir = cfg_dict['data_dir']
        config_obj.start_date = cfg_dict['start_date']
        config_obj.end_date = cfg_dict['end_date']
        config_obj.form_type = cfg_dict['form_type']
        config_obj.last_update = cfg_dict['last_update']
        config_obj.overwrite = cfg_dict['overwrite']
        config_obj.num_doc = cfg_dict['num_doc']
        config_obj.log_level = cfg_dict['log_level']
        config_obj.max_workers = cfg_dict['max_workers']
        # force_update remains at its default (False) unless modified elsewhere
    except KeyError as e:
        logger.critical(
            "Fatal Error: Missing expected key '%s' in loaded configuration dictionary.", e)
        print(
            f"Fatal Error: Configuration dictionary missing key '{e}'. Exiting.")
        raise SystemExit("Configuration validation failed.")  # Terminate

    # Log the successful loading of configuration.
    logger.info("Configuration successfully loaded from %s.", CONFIG_FILE)

    # Validate and ensure the data directory exists.
    try:
        # Use os.path.abspath for clearer logging and consistency
        abs_data_dir = os.path.abspath(config_obj.data_dir)
        os.makedirs(abs_data_dir, exist_ok=True)
        # Update data_dir to absolute path in the config object
        config_obj.data_dir = abs_data_dir
        logger.debug("Ensured data directory exists: %s", config_obj.data_dir)
    except OSError as e:
        # Log a warning but allow execution to continue; subsequent file ops might fail.
        logger.warning(
            "Could not create or access data directory '%s': %s. File operations may fail.", config_obj.data_dir, e)

    return config_obj


# --- File System and Path Operations ---

def return_forms_to_extract(data_dir: str, form_type: str = '*', year: str = '*') -> List[str]:
    """
    Identifies EDGAR filing documents requiring item extraction.

    Constructs a search pattern based on the provided data directory, form type, and year.
    Retrieves a list of all matching filing documents. It then determines which of these
    files have already been processed by checking for corresponding output files in the
    'extract' directory structure. Files without corresponding extracted output are returned.

    Args:
        data_dir (str): The base directory containing the structured EDGAR forms
                        (e.g., './data/'). The function expects a subdirectory structure like
                        'forms/[form_type]/[year]/[filename]'.
        form_type (str): The specific form type to filter (e.g., '10-K', '10-Q').
                         Defaults to '*' to include all form types.
        year (str): The specific year to filter (e.g., '2023'). Defaults to '*'
                    to include all years.

    Returns:
        List[str]: A list of absolute file paths corresponding to the filing documents
                   that require item extraction (i.e., have not been previously processed).
                   Returns an empty list if no unprocessed files match the criteria.
    """
    # Construct the search pattern for input filing documents. Normalize path separators.
    forms_search_pattern = os.path.join(
        data_dir, 'forms', form_type, year, '*.htm*').replace('\\', '/')
    logger.info("Searching for input forms using pattern: %s",
                forms_search_pattern)
    # Use glob to find all matching input files.
    # Consider adding recursive=True if structure is deeper
    input_files = glob(forms_search_pattern, recursive=True)
    logger.debug(
        "Found %d potential input files matching pattern.", len(input_files))

    # Construct the search pattern for already extracted output files.
    # Assumes extraction saves files like extract/[form_type]/[item_number]/[year]/[original_filename].txt
    # We only need to check for the existence of *any* extracted item for a given input file.
    # Checking for a specific item (e.g., item1) is sufficient.
    extracted_search_pattern = os.path.join(
        data_dir, 'extract', form_type, '*', year, '*.txt').replace('\\', '/')
    logger.debug("Searching for existing extracted files using pattern: %s",
                 extracted_search_pattern)
    # Find all extracted files.
    extracted_files = glob(extracted_search_pattern, recursive=True)

    # Create a set of base filenames (without extension) from the extracted files for efficient lookup.
    # Example: '/path/to/data/extract/10-K/item1/2023/0001193125-23-000000.txt' -> '0001193125-23-000000'
    try:
        # Normalize paths before processing
        extracted_filenames_set = {
            os.path.splitext(os.path.basename(file.replace('\\', '/')))[0]
            for file in extracted_files
        }
        logger.debug("Identified %d unique base filenames from existing extracted files.", len(
            extracted_filenames_set))
    except Exception as e:
        logger.error(
            "Error processing extracted file list: %s. Proceeding without exclusion.", e, exc_info=True)
        extracted_filenames_set = set()  # Default to empty set on error

    # Filter the input files list, retaining only those whose base filename is NOT in the extracted set.
    files_to_extract = []
    skipped_count = 0
    for file_path in input_files:
        try:
            # Normalize path and get base filename
            normalized_path = file_path.replace('\\', '/')
            base_filename = os.path.splitext(
                os.path.basename(normalized_path))[0]
            if base_filename not in extracted_filenames_set:
                # Keep the normalized path
                files_to_extract.append(normalized_path)
            else:
                skipped_count += 1
        except Exception as e:
            logger.warning(
                "Error processing input file path '%s': %s. Skipping this file.", file_path, e)

    # Log the result of the filtering process.
    logger.info("Identified %d files requiring extraction (%d skipped as potentially processed).", len(
        files_to_extract), skipped_count)
    return files_to_extract


def save_extracted_item(data_dir: str, form_type: str, item_number: str, year: str, original_file_name: str, content: str):
    """
    Persists the extracted textual content of a specific item to a designated file.

    Constructs the output path based on the provided parameters, creating necessary
    subdirectories. Writes the provided content string to a text file named after the
    original filing document.

    Args:
        data_dir (str): The base directory designated for storing extracted data.
        form_type (str): The category of the filing form (e.g., '10-K', '10-Q').
        item_number (str): The identifier of the extracted item (e.g., 'item1', 'item7', 'part-1-item2').
                           This is used to structure the output directories.
        year (str): The fiscal year associated with the filing document.
        original_file_name (str): The filename of the source EDGAR document (e.g., '0001193125-23-000000.html').
                                  The extension will be changed to '.txt'.
        content (str): The textual content extracted for the specified item.
    """
    try:
        # Construct the output directory path. Normalize separators.
        output_dir = os.path.join(
            data_dir, 'extract', form_type, item_number, year).replace('\\', '/')
        # Ensure the output directory exists.
        os.makedirs(output_dir, exist_ok=True)

        # Determine the output filename by changing the original extension to .txt.
        base_name = os.path.splitext(original_file_name)[0]
        output_filename = f"{base_name}.txt"
        output_filepath = os.path.join(
            output_dir, output_filename).replace('\\', '/')

        # Write the extracted content to the file using UTF-8 encoding.
        with open(output_filepath, 'w', encoding="utf-8") as f:
            # Write empty string if content is None or empty
            f.write(content if content else "")

        logger.debug("Successfully saved item '%s' for %s to %s",
                     item_number, original_file_name, output_filepath)

    except OSError as e:
        logger.error("File system error saving item '%s' for %s to directory %s: %s",
                     item_number, original_file_name, output_dir, e)
    except Exception as e:
        logger.error("Unexpected error saving item '%s' for %s: %s",
                     item_number, original_file_name, e, exc_info=True)


# --- Asynchronous Extraction Task ---

async def extract_item_async(file_path: str, data_dir: str, form_type: str, year: str, file_name: str,debug: bool = False):
    """
    Performs the item extraction process for a single EDGAR filing document.

    Reads the content of the specified file, parses it using BeautifulSoup, and invokes
    the appropriate extraction function based on the form type (10-K or 10-Q).
    Saves each successfully extracted item using the `save_extracted_item` function.

    Args:
        file_path (str): The full path to the input EDGAR filing document (.html/.htm).
        data_dir (str): The base directory for saving extracted data.
        form_type (str): The type of the filing form ('10-K', '10-Q').
        year (str): The year associated with the filing document.
        file_name (str): The base filename of the input document (e.g., '0001193125-23-000000.html').
    """
    logger.debug("Initiating extraction for: %s", file_name)
    try:
        # Read the content of the HTML/HTM file.
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Parse the HTML content. Use 'lxml' for potentially better performance if installed,
        # otherwise fallback to 'html.parser'.
        # The XMLParsedAsHTMLWarning is suppressed globally near the imports.
        try:
            # Attempt to use lxml first
            soup = BeautifulSoup(content, 'lxml')
            logger.debug("Using lxml parser for %s", file_name)
        except Exception:  # Broad exception catch if lxml fails or is not installed
            logger.debug(
                "lxml parser failed or not found, using html.parser for %s", file_name)
            soup = BeautifulSoup(content, 'html.parser')

        # Select extraction logic based on form type.
        if form_type == '10-K':
            logger.debug("Processing as 10-K: %s", file_name)
            # Employ the 10-K specific extraction function.
            # Pass necessary arguments; 'debug=False' assumed standard operation.
            extraction_result = extract_all_items_10k(
                soup=soup, html_content=content, file_path=file_path, debug=False)

            # Process and save each relevant item for 10-K.
            items_to_save_10k = {
                "item1": extraction_result.get("item1_text"),
                "item1A": extraction_result.get("item1a_text"),
                "item7": extraction_result.get("item7_text")
            }
            for item_num, item_content in items_to_save_10k.items():
                if item_content is not None:  # Check if item was found
                    save_extracted_item(
                        data_dir, form_type, item_num, year, file_name, str(item_content))
                else:
                    if debug: # Only log if debug is enabled
                        logger.debug(
                            "Item '%s' not found or extraction failed for 10-K file: %s", item_num, file_name)
                    # Save empty file if item not found
                    save_extracted_item(
                        data_dir, form_type, item_num, year, file_name, str(''))

        elif form_type == '10-Q':
            logger.debug("Processing as 10-Q: %s", file_name)
            # Employ the 10-Q specific extraction function.
            extraction_result = extract_all_items_10q(soup=soup, html_content=content)  # Pass soup object

            # Process and save each relevant item for 10-Q.
            items_to_save_10q = {
                "part-1-item2": extraction_result.get("part1item2extract"),
                "part-2-item1a": extraction_result.get("part2item1Aextract")
            }
            for item_num, item_content in items_to_save_10q.items():
                if item_content is not None:  # Check if item was found
                    save_extracted_item(
                        data_dir, form_type, item_num, year, file_name, str(item_content))
                else:
                    if debug: # Only log if debug is enabled
                        logger.warning(
                            "Item '%s' not found or extraction failed for 10-Q file: %s", item_num, file_name)
                    #save empty file if item not found 
                    save_extracted_item(
                        data_dir, form_type, item_num, year, file_name, str(item_content))

        else:
            # Log if the form type is not supported by the current extraction logic.
            logger.warning(
                "Unsupported form type '%s' encountered for file: %s. Skipping extraction.", form_type, file_name)

        logger.debug("Completed extraction for: %s", file_name)

    except FileNotFoundError:
        logger.error("Input file not found during extraction: %s", file_path)
        raise  # Re-raise FileNotFoundError to be caught by the wrapper
    except Exception as e:
        # Log any other exceptions encountered during the extraction process for a single file.
        logger.error("Error during extraction process for file %s: %s",
                     file_name, e, exc_info=True)
        raise  # Re-raise exception to be caught by the wrapper


# --- Asynchronous Task Wrapper for Concurrency and Progress ---

async def extract_and_update_progress(file_path: str, data_dir: str, form_type: str, year: str, file_name: str, pbar: async_tqdm, semaphore: asyncio.Semaphore) -> Tuple[str, Optional[Exception]]:
    """
    A wrapper coroutine for `extract_item_async` that manages concurrency and progress updates.

    Acquires a semaphore slot before executing the core extraction logic, thereby limiting
    the number of concurrently running extractions. Updates the shared `tqdm.asyncio`
    progress bar upon completion, regardless of success or failure.

    Args:
        file_path (str): The full path to the input EDGAR filing document.
        data_dir (str): The base directory for saving extracted data.
        form_type (str): The type of the filing form ('10-K', '10-Q').
        year (str): The year associated with the filing document.
        file_name (str): The base filename of the input document.
        pbar (async_tqdm): The `tqdm.asyncio` progress bar instance to update.
        semaphore (asyncio.Semaphore): The semaphore instance controlling concurrency.

    Returns:
        Tuple[str, Optional[Exception]]: A tuple containing the filename and either None (on success)
                                         or the Exception object encountered (on failure).
    """
    exception_occurred: Optional[Exception] = None
    try:
        # Acquire the semaphore. If the semaphore counter is zero, this will block
        # until another task releases the semaphore.
        async with semaphore:
            logger.debug("Semaphore acquired for %s", file_name)
            # Execute the core extraction logic.
            await extract_item_async(file_path, data_dir, form_type, year, file_name)
            # If execution reaches here without exceptions, it's considered successful.
            # logger.info("Successfully processed: %s", file_name,exc_info=False)
    except Exception as e:
        # Catch any exception raised by extract_item_async or during semaphore acquisition.
        # Error logging is handled within extract_item_async or here if it's a different error.
        logger.error(
            "Wrapper caught exception during processing of %s: %s", file_name, e)
        exception_occurred = e
    finally:
        # Ensure the progress bar is updated once this task wrapper finishes.
        pbar.update(1)
        logger.debug("Progress bar updated for %s", file_name)
        # The semaphore is automatically released upon exiting the 'async with' block.

    # Return the filename and the exception (if any) for result aggregation.
    return file_name, exception_occurred


# --- Main Asynchronous Orchestration Function ---

async def main_async(cfg: Config):
    """
    Orchestrates the concurrent extraction of items from EDGAR filings.

    Identifies files needing processing, sets up an asynchronous task for each file
    using a concurrency-limiting semaphore, executes these tasks concurrently via
    `asyncio.gather`, monitors progress using `tqdm.asyncio`, and logs summary results.

    Args:
        cfg (Config): The configuration object containing parameters like data_dir
                      and max_workers.
    """
    data_dir = cfg.data_dir
    max_workers = cfg.max_workers  # Use configured concurrency limit

    logger.info(
        "Initiating asynchronous item extraction process. Max concurrent tasks: %d", max_workers)

    # Identify the list of files requiring extraction.
    # Currently checks all form types ('*') and years ('*'). Modify if specific filtering is needed here.
    files_to_extract = return_forms_to_extract(
        data_dir=data_dir, form_type='*', year='*')
    total_queue = len(files_to_extract)

    # Exit gracefully if no files are found for processing.
    if total_queue == 0:
        logger.info(
            "No unprocessed files found matching the criteria. Extraction process concluding.")
        return

    logger.info("Preparing to process %d files.", total_queue)

    # Initialize the semaphore to control the level of concurrency.
    semaphore = asyncio.Semaphore(max_workers)
    # List to hold the asyncio task objects.
    tasks = []
    # List to store results after tasks complete.
    results = []
    
    # Initialize the asyncio-compatible progress bar.
    pbar = async_tqdm(total=total_queue, desc='Extracting Items',
                      unit='file', smoothing=0.1)

    # Create and schedule a task for each file identified for extraction.
    for file_path in files_to_extract:
        try:
            # Extract necessary components (form_type, year, filename) from the file path.
            # Assumes path structure: .../data_dir/forms/[form_type]/[year]/[filename]
            path_parts = file_path.split('/')
            if len(path_parts) < 4:
                raise ValueError(f"Unexpected path structure: {file_path}")
            file_name = path_parts[-1]
            year = path_parts[-2]
            form_type = path_parts[-3]

            # Validate extracted components if necessary (e.g., check if year is numeric).
            if not year.isdigit():
                logger.warning(
                    "Could not parse valid year from path '%s'. Using '%s'.", file_path, year)
            # Add more validation for form_type if needed.

            # Create an asyncio task for the wrapper coroutine.
            task = asyncio.ensure_future(extract_and_update_progress(
                file_path, data_dir, form_type, year, file_name, pbar, semaphore
            ))
            tasks.append(task)

        except (IndexError, ValueError) as e:
            # Log error if path splitting or component extraction fails for a file.
            logger.error(
                "Error parsing path components for file '%s': %s. Skipping this file.", file_path, e)
            pbar.update(1)  # Ensure progress bar reflects the skipped file.
        except Exception as e:
            # Catch any other unexpected errors during task preparation.
            logger.error(
                "Unexpected error preparing task for file '%s': %s. Skipping this file.", file_path, e, exc_info=True)
            pbar.update(1)  # Ensure progress bar reflects the skipped file.

    if tasks:  # Proceed only if tasks were successfully created.
        # `asyncio.gather` runs tasks concurrently. `return_exceptions=True` ensures that
        # if one task fails with an exception, gather waits for all others and returns
        # the exception object in the results list for the failed task.
        results = await asyncio.gather(*tasks, return_exceptions=True)
    else:
        logger.warning("No valid tasks were created for execution.")

    # Close the progress bar after all tasks have finished or failed.
    pbar.close()

    # --- Process and Summarize Results ---
    successful_count = 0
    failed_count = 0
    failed_files = []

    for result in results:
        if isinstance(result, Exception):
            # Case 1: An exception occurred directly within asyncio.gather or the task scheduling.
            failed_count += 1
            logger.warning(
                "A task execution failed within asyncio.gather: %s", result)
            # Cannot easily determine which file failed in this specific case without more context.
        elif isinstance(result, tuple) and len(result) == 2:
            # Case 2: Result is from our wrapper function (filename, exception_or_none).
            file_name_res, error_res = result
            if error_res is None:
                # Subcase 2a: Extraction for this file succeeded.
                successful_count += 1
            else:
                # Subcase 2b: Extraction for this file failed (exception caught in wrapper).
                failed_count += 1
                failed_files.append(file_name_res)
                # Detailed error was already logged by the wrapper or extract_item_async.
        else:
            # Case 3: Unexpected result format returned by asyncio.gather.
            failed_count += 1
            logger.error(
                "Received unexpected result format from asyncio.gather: %s", type(result))

    # Log the final summary of the extraction process.
    logger.info("-" * 60)
    logger.info("Asynchronous Extraction Process Completed.")
    logger.info("Summary: %d files processed successfully.", successful_count)
    logger.info("Summary: %d files failed during processing.", failed_count)
    if failed_files:
        # Log the first few failed filenames for easier debugging.
        log_limit = 10
        failed_sample = failed_files[:log_limit]
        ellipsis = "..." if len(failed_files) > log_limit else ""
        logger.warning("Failed files include: %s%s",
                       ', '.join(failed_sample), ellipsis)
    logger.info("-" * 60)


# --- Main Script Entry Point ---

def main():
    """
    The main entry point for the EDGAR item extraction script.

    Initializes configuration, sets up logging, and invokes the primary asynchronous
    extraction orchestration function (`main_async`).
    """
    # --- Configuration Loading ---
    # process_config handles loading/validation and returns a Config object.
    # It will exit the script if configuration is invalid or missing.
    try:
        cfg = process_config()
    except SystemExit as e:
        # Exit message already printed by process_config
        return  # Stop execution

    # --- Logging Setup ---
    # Configure logging based on parameters from the loaded configuration.
    # This should happen after process_config ensures cfg is valid.
    setup_logging(DEFAULT_LOG_DIR, DEFAULT_LOG_FILENAME, cfg.log_level)

    # --- Script Start Logging ---
    logger.info("%s Script Execution Started %s", "=" * 30, "=" * 30)
    logger.info("Configuration Parameters:")
    logger.info("  - Data Directory: %s", cfg.data_dir)
    logger.info("  - Log Level: %s", cfg.log_level)
    logger.info("  - Max Concurrent Workers: %d", cfg.max_workers)
    # Log other config parameters if they become relevant to this script's logic
    # logger.info("  - Overwrite Flag: %s", cfg.overwrite)
    # logger.info("  - Document Limit: %s", cfg.num_doc if cfg.num_doc >= 0 else "None")
    logger.info("-" * 70)  # Separator

    # --- Execute Asynchronous Extraction ---
    # Run the main asynchronous function using the asyncio event loop.
    # asyncio.run() manages the event loop lifecycle.
    try:
        asyncio.run(main_async(cfg))
    except Exception as e:
        logger.critical(
            "An unhandled exception occurred during asynchronous execution: %s", e, exc_info=True)
        # Potentially perform cleanup actions here if necessary.
    finally:
        # --- Script End Logging ---
        logger.info("%s Script Execution Finished %s", "=" * 30, "=" * 30)


# --- Script Execution Guard ---
if __name__ == "__main__":
    # This ensures the main function is called only when the script is executed directly.
    main()
