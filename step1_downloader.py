# -*- coding: utf-8 -*-
"""
EDGAR Submissions Downloader Script (Original Code Base).

This script automates the process of downloading EDGAR (Electronic Data Gathering,
Analysis, and Retrieval system) submission files from the SEC (Securities and Exchange Commission)
based on specified criteria provided via a configuration file.

Core Functionality:
1.  **Configuration Management:**
    - Loads settings exclusively from a `config.ini` file.
    - If `config.ini` doesn't exist, it interactively prompts the user for necessary
      details (email, company name, data directory, date range, form types) and
      creates the file.
    - Automatically forces an update of the submissions index on the first run or
      if the index is outdated (based on 'last_update' field in config).
2.  **Logging:** Sets up logging to capture information, warnings, and errors,
    outputting to both a file (`downloader.log` within the data directory) and
    the console.
3.  **SEC Request Header:** Configures the `User-Agent` header for SEC requests
    using the provided email and company name, as required by SEC guidelines.
4.  **Index Management:**
    - Downloads the SEC's bulk submissions index (`submissions.zip`).
    - Processes the archive to extract metadata for relevant filings based on form type.
    - Creates or updates a local CSV index (`submissions_index.csv`) with filing
      details (accession number, CIK, company name, form type, filing date, URL).
    - Merges new data with existing index data, avoiding duplicates.
5.  **Filtering:** Filters the local CSV index based on the configured date range
    and form types.
6.  **Concurrent Downloading:**
    - Identifies which filtered submissions are missing locally (unless overwriting is enabled).
    - Downloads the required submission files (HTML/text) concurrently using
      `asyncio` and `aiohttp` for efficiency, respecting SEC rate limits (10/sec).
    - Organizes downloaded files into subdirectories based on form type and year.

Usage:
    Run the script from the command line: `python step1-downloader.py`
    Ensure `config.ini` is present in the same directory or be prepared to enter
    configuration details on the first run.
"""

import configparser
from datetime import datetime, date
import asyncio
import csv
import json
import logging
import os
import shutil
import tempfile
import time
import urllib.request
import urllib.error
from typing import Any, Dict, List, Tuple, Optional, Set
from zipfile import ZipFile, BadZipFile

import aiohttp
import pandas as pd
from tqdm import tqdm
from tqdm.asyncio import tqdm as async_tqdm

# --- Global Constants and Defaults ---

# Default date range: Current calendar year.
DEFAULT_START_DATE: str = str(date(date.today().year, 1, 1))
DEFAULT_END_DATE: str = str(date(date.today().year, 12, 31))

# URL for the SEC's bulk submissions index zip file.
SUBMISSIONS_URL: str = 'https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip'

# Default filenames for generated files.
DEFAULT_INDEX_FILENAME: str = 'submissions_index.idx'
DEFAULT_LOG_DIR: str = 'logs'
DEFAULT_LOG_FILENAME: str = 'step1_downloader.log'

# Default SEC request header; updated by `update_sec_header` function.
# SEC requires a custom User-Agent: "Sample Company Name AdminContact@example.com"
SEC_REQUEST_HEADER: Dict[str, str] = {
    'User-Agent': 'YourCompany YourContact@example.com'}

# Expected columns in the local submissions index CSV file.
CSV_INDEX_COLUMNS: List[str] = [
    'accession_number', 'cik', 'sic', 'company_name', 'fiscal_year_end',
    'state_of_incorporation', 'form_type','filing_date', 'report_date', 'url'
]


# --- Logger Setup ---
# Initialize the logger for this module.
logger = logging.getLogger(__name__)


def setup_logging(log_dir: str, log_filename: str, level: str):
    """
    Configures logging to output messages to both a file and the console.

    Clears existing handlers on the root logger before adding new ones.

    Args:
        log_dir (str): The directory where the log file will be created.
                       It will be created if it doesn't exist.
        log_filename (str): The name of the log file (e.g., 'downloader.log').
        level (str): The minimum logging level to capture (e.g., 'INFO', 'DEBUG').
                     Case-insensitive. Defaults to INFO if invalid.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError as e:
        # Use print because logging might not be configured yet if makedirs fails
        print(
            f"Error creating log directory {log_dir}: {e}. Log file might not be created.")
        # Original code did not return here, allowing potential failure later.
        # Maintaining original behavior.

    log_filepath = os.path.join(log_dir, log_filename)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # Get the root logger and clear existing handlers
    root_logger = logging.getLogger()
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    # File Handler: Logs messages to the specified file.
    try:
        file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except OSError as e:
        # Use print as fallback if file handler fails
        print(f"Error setting up file logging to {log_filepath}: {e}")
        # Original code continued execution even if file logging failed.

    # Console Handler: Logs messages to the standard output (console).
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Set the logging level for the root logger.
    root_logger.setLevel(log_level)

    # Log the configuration status (only if handlers were added)
    if root_logger.hasHandlers():
        logger.info("Logging configured. Level: %s. Log file: %s",
                    level.upper(), log_filepath if 'file_handler' in locals() and isinstance(file_handler, logging.FileHandler) else "Not Created")
    else:
        print(
            f"Logging setup failed. Could not add handlers. Level: {level.upper()}")


# --- CSV Index Handling Functions ---

def get_index_csv_path(data_dir: str) -> str:
    """
    Constructs the full, absolute path to the submissions index CSV file.

    Args:
        data_dir (str): The base directory where data (including the index) is stored.

    Returns:
        str: The absolute path to the index CSV file.
    """
    # Original code used relative path joining directly.
    return os.path.join(data_dir,'index',DEFAULT_INDEX_FILENAME)


def load_index_csv(csv_path: str) -> pd.DataFrame:
    """
    Loads the submissions index data from the specified CSV file path.

    Handles cases where the file doesn't exist or is empty. If columns defined
    in `CSV_INDEX_COLUMNS` are missing, they are added with NA values, and the
    file is resaved with the correct columns.

    Args:
        csv_path (str): The path to the CSV index file.

    Returns:
        pd.DataFrame: A DataFrame containing the index data. Returns an empty
                      DataFrame with the expected columns if the file doesn't exist,
                      is empty, or an error occurs during loading.
    """
    if os.path.exists(csv_path):
        try:
            # Load CSV with specific dtypes for 'cik' and 'accession_number'
            # Original code didn't specify low_memory=False
            df = pd.read_csv(csv_path, dtype={
                             'cik': str, 'accession_number': str})
            logger.info("Loaded %d records from index file: %s",
                        len(df), csv_path)

            # Check for missing columns and add them if needed
            missing_cols = False
            for col in CSV_INDEX_COLUMNS:
                if col not in df.columns:
                    logger.warning(
                        "Index CSV missing expected column: '%s'. Adding it with NA values.", col)
                    df[col] = pd.NA  # Use pandas NA for consistency
                    missing_cols = True

            # Ensure columns are in the standard order and save if changes were made
            # Original logic reordered/saved only if columns were missing.
            if missing_cols:
                df = df[CSV_INDEX_COLUMNS]  # Reorder to standard
                logger.info("Saving index file with added/reordered columns.")
                save_index_csv(df, csv_path)  # Resave with correct structure
            # Ensure the returned DF always has the standard columns, even if no save occurred
            elif df.columns.tolist() != CSV_INDEX_COLUMNS:
                df = df[CSV_INDEX_COLUMNS]

            return df
        except pd.errors.EmptyDataError:
            logger.warning(
                "Index file is empty: %s. Returning empty DataFrame.", csv_path)
            # Return an empty DataFrame with the correct columns
            return pd.DataFrame(columns=CSV_INDEX_COLUMNS)
        except Exception as e:
            logger.error(
                "Error loading index file %s: %s. Returning empty DataFrame.", csv_path, e, exc_info=True)
            # Return an empty DataFrame with the correct columns on error
            return pd.DataFrame(columns=CSV_INDEX_COLUMNS)
    else:
        logger.info(
            "Index file not found: %s. Returning empty DataFrame.", csv_path)
        # Return an empty DataFrame with the correct columns if file not found
        return pd.DataFrame(columns=CSV_INDEX_COLUMNS)


def save_index_csv(df: pd.DataFrame, csv_path: str):
    """
    Saves the provided DataFrame to the specified CSV index file path.

    Ensures the directory exists and that all required columns are present
    (adding missing ones with NA) and in the correct order before saving.

    Args:
        df (pd.DataFrame): The DataFrame containing index data to save.
        csv_path (str): The path where the CSV file should be saved.
    """
    try:
        # Ensure the target directory exists
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        # Create a copy to avoid modifying the original DataFrame
        df_to_save = df.copy()

        # Ensure all standard columns exist, adding NA if necessary
        for col in CSV_INDEX_COLUMNS:
            if col not in df_to_save.columns:
                logger.warning(
                    "Column '%s' missing in DataFrame during save. Adding with NA values.", col)
                df_to_save[col] = pd.NA  # Use pandas NA

        # Ensure columns are in the standard order before saving
        df_to_save = df_to_save[CSV_INDEX_COLUMNS]

        # Save to CSV using minimal quoting
        df_to_save.to_csv(csv_path, index=False,
                          quoting=csv.QUOTE_MINIMAL, encoding='utf-8')
        logger.info("Saved %d records to index file: %s",
                    len(df_to_save), csv_path)
    except Exception as e:
        logger.error("Error saving index file %s: %s",
                     csv_path, e, exc_info=True)

# --- SEC Header Update ---

# Forward reference for type hint as Config class is defined later


def create_sec_header(cfg: 'Config') -> Dict[str, str]:
    """
    Creates the SEC request header dictionary with the User-Agent string
    formatted according to SEC requirements, using the company name and email
    from the configuration object.

    Args:
        cfg (Config): The configuration object containing `company` and `email` attributes.

    Returns:
        Dict[str, str]: The dictionary containing the 'User-Agent' header.
    """
    # Format: "Sample Company Name AdminContact@example.com"
    user_agent = f"{cfg.company} {cfg.email}"
    header = {'User-Agent': user_agent}
    logger.info("Created SEC User-Agent header: %s", user_agent)
    return header

# --- Submission Processing Logic (from submissions.zip) ---


class DownloadProgressBar(tqdm):
    """
    Custom progress bar for monitoring file downloads using `urllib.request.urlretrieve`.

    Inherits from `tqdm` and provides a `update_to` method compatible with the
    `reporthook` argument of `urlretrieve`.
    """

    def update_to(self, b: int = 1, bsize: int = 1, tsize: Optional[int] = None):
        """
        Callback function for `urlretrieve` to update the progress bar.

        Args:
            b (int): Number of blocks transferred so far. Defaults to 1.
            bsize (int): Size of each block in bytes. Defaults to 1.
            tsize (Optional[int]): Total size of the file in bytes. Defaults to None.
                                   If provided, sets the total for the progress bar.
        """
        if tsize is not None:
            self.total = tsize
        # Calculate bytes transferred and update the progress bar
        self.update(b * bsize - self.n)


def download_url(url: str, user_agent_header: Dict[str, str]) -> Optional[str]:
    """
    Downloads a file from a given URL to a temporary directory using urllib.

    Displays a progress bar via `DownloadProgressBar`. Cleans up the temporary
    directory only if the download fails before completion.

    Args:
        url (str): The URL of the file to download.
        user_agent_header (Dict[str, str]): A dictionary containing the User-Agent
                                             header for the request.

    Returns:
        Optional[str]: The full path to the downloaded file in the temporary
                       directory if successful, otherwise None. The caller is
                       responsible for handling the file/directory after success.
                       Returns None if any error occurs during download.
    """
    filename = os.path.basename(url)
    temp_dir: Optional[str] = None  # Initialize for finally block
    local_filename: Optional[str] = None  # Initialize for finally block

    try:
        # Create a unique temporary directory for the download
        temp_dir = tempfile.mkdtemp(prefix="edgar_download_")
        local_path = os.path.join(temp_dir, filename)
        logger.info(
            "Attempting download %s to temporary directory %s", filename, temp_dir)

        # Setup urllib opener with the custom User-Agent
        opener = urllib.request.build_opener()
        opener.addheaders = list(user_agent_header.items())
        urllib.request.install_opener(opener)

        # Download with progress bar
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=f'Downloading {filename}') as t:
            # urlretrieve downloads the file to local_path
            local_filename, _ = urllib.request.urlretrieve(
                url, filename=local_path, reporthook=t.update_to)

        # Basic validation: Check if file exists and is not empty
        if not os.path.exists(local_filename) or os.path.getsize(local_filename) == 0:
            # Raise error if download resulted in missing or empty file
            raise ValueError("Downloaded file is missing or empty.")

        logger.info("Successfully downloaded %s to %s",
                    filename, local_filename)
        # Return the path to the downloaded file; caller manages it now
        return local_filename

    except urllib.error.URLError as e:
        logger.error("URL Error downloading %s: %s", url, e.reason)
    except ValueError as e:  # Catch specific error from validation
        logger.error("Download error for %s: %s", url, e)
    except Exception as e:
        logger.error("Unexpected download error for %s: %s",
                     url, e, exc_info=True)

    # Cleanup: Remove the temp dir ONLY if download failed before returning successfully
    finally:
        # Check if temp_dir was created and if local_filename was NOT successfully assigned
        # (i.e., an exception occurred before the 'return local_filename' statement)
        if temp_dir and os.path.exists(temp_dir) and 'local_filename' not in locals() or not local_filename:
            # This condition aims to match original logic: cleanup only on failure before return
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
                logger.debug(
                    "Cleaned up temporary directory after failed download: %s", temp_dir)
            except OSError as e_clean:
                logger.error(
                    "Error removing temporary directory %s: %s", temp_dir, e_clean)

    return None  # Return None if any error occurred


def merge_submission_dicts(to_merge: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """
    Merges data from multiple submission dictionaries (from paginated JSON files).

    Assumes dictionaries share keys and values are lists; concatenates these lists.
    Handles cases where values might not be lists initially.

    Args:
        to_merge (List[Dict[str, Any]]): A list of dictionaries to merge.

    Returns:
        Dict[str, List[Any]]: A single dictionary where each key maps to a
                              concatenated list of values. Returns an empty
                              dictionary if input is empty or merging fails.
    """
    if not to_merge:
        return {}

    merged: Dict[str, List[Any]] = {}
    try:
        # Find the first non-empty dictionary to determine keys
        # Original used next() without default
        first_valid_dict = next((d for d in to_merge if d), {})
        if not first_valid_dict:
            logger.warning("Attempted to merge a list of empty dictionaries.")
            return {}

        keys_to_merge = first_valid_dict.keys()

        for k in keys_to_merge:
            # Chain values from all dicts for the current key 'k'
            # Original logic handled potential non-list values slightly differently.
            # This version aims for robustness based on observed SEC structure.
            key_values = []
            for d in to_merge:
                val = d.get(k)
                if isinstance(val, list):
                    key_values.extend(val)
                elif val is not None:  # Add non-list, non-None values
                    key_values.append(val)

            merged[k] = key_values
            # Original code had a check here to handle cases where the first dict's value wasn't a list
            # if not merged[k] and k in first_valid_dict and not isinstance(first_valid_dict[k], list):
            #     merged[k] = [d.get(k) for d in to_merge if d.get(k)] # This seemed potentially redundant

    except StopIteration:  # If next() fails without default
        logger.warning(
            "Attempted to merge a list of empty or invalid dictionaries.")
        return {}
    except Exception as e:
        logger.error("Error merging submission dictionaries: %s",
                     e, exc_info=True)
        return {}  # Return empty on error

    return merged


def process_single_submission_json(file_info: str, zip_file_obj: ZipFile, relevant_form_types: Set[str]) -> List[Dict[str, Any]]:
    """
    Processes a single CIK JSON file within the submissions.zip archive.

    Extracts filing details (metadata) that match the specified `relevant_form_types`.
    Handles the SEC's paginated submission data structure by merging 'recent' and 'files' sections.

    Args:
        file_info (str): The path/name of the JSON file inside the zip archive
                         (e.g., 'CIK0000320193.json').
        zip_file_obj (ZipFile): An open `ZipFile` object for `submissions.zip`.
        relevant_form_types (Set[str]): A set of form type prefixes (e.g., {'10-K', '10-Q'})
                                        to filter the filings.

    Returns:
        List[Dict[str, Any]]: A list of dictionaries, each representing a relevant filing
                              with keys matching `CSV_INDEX_COLUMNS`. Returns an empty list
                              if the file isn't a valid CIK JSON, no relevant filings
                              are found, or an error occurs.
    """
    filings_list: List[Dict[str, Any]] = []
    basename = os.path.basename(file_info)
    cik: Optional[str] = None  # Initialize CIK

    # Basic check: Ensure it looks like a CIK JSON file (CIK followed by digits .json)
    if not (basename.endswith('.json') and basename.startswith('CIK') and basename[3:-5].isdigit()):
        return filings_list  # Skip non-CIK files silently (original behavior)

    try:
        # Extract CIK from filename, removing leading zeros
        cik_str = basename[3:-5]
        cik = cik_str.lstrip('0')
        if not cik:  # Handle case where CIK is '0000000000' -> '0'
            cik = '0'

        # Open and load the main CIK JSON file from the zip archive
        with zip_file_obj.open(file_info) as g:
            data = json.load(g)

        # Navigate the JSON structure to get filings data
        filings_data = data.get("filings", {})
        recent_filings = filings_data.get(
            "recent", {})  # Data for most recent filings

        # Check for paginated submission files listed in the 'files' array
        paginated_submissions = filings_data.get("files", [])
        if paginated_submissions:  # Check if the list is not empty
            logger.debug(
                "Found paginated submission data for CIK %s. Merging...", cik)
            to_merge = [recent_filings]  # Start merging with the 'recent' data
            # Process each entry in the 'files' list
            for submission_page_info in paginated_submissions:
                page_filename = submission_page_info.get(
                    "name")  # Get filename of the next page
                if page_filename:
                    try:
                        # Open and load the JSON data from the paginated file within the zip
                        with zip_file_obj.open(page_filename) as g_append:
                            page_data = json.load(g_append)
                            # Add data to the list for merging
                            to_merge.append(page_data)
                    except KeyError:
                        logger.warning(
                            "Paginated file %s listed for CIK %s not found in zip.", page_filename, cik)
                    except json.JSONDecodeError:
                        logger.warning(
                            "Could not decode JSON from paginated file %s for CIK %s.", page_filename, cik)
                    except Exception as page_err:
                        # Log warning if a specific paginated file fails to process
                        logger.warning(
                            "Could not process paginated file %s for CIK %s: %s", page_filename, cik, page_err)

            # Merge 'recent' data with all loaded paginated data
            recent_filings = merge_submission_dicts(to_merge)

        # Extract lists of filing details from the (potentially merged) recent_filings dictionary
        # Use .get() with default empty list [] for safety if keys are missing
        forms = recent_filings.get('form', [])
        accession_numbers = recent_filings.get('accessionNumber', [])
        filing_dates = recent_filings.get('filingDate', [])
        report_dates = recent_filings.get('reportDate', [])
        primary_documents = recent_filings.get('primaryDocument', [])
        

        # Check consistency: all lists should have the same length
        num_filings = len(forms)
        if not (len(accession_numbers) == num_filings and
                len(filing_dates) == num_filings and
                len(primary_documents) == num_filings):
            logger.warning("Inconsistent lengths of filing detail lists in %s for CIK %s. Skipping.",
                           file_info, cik)
            return filings_list  # Skip this CIK file if data is inconsistent

        # Get company name from the main JSON data, provide default if missing
        company_name = data.get("name", " ") # Get company name
        sic = data.get("sic", " ")  # Get SIC code
        fiscal_year_end = data.get("fiscalYearEnd", " ")  # Get fiscal year end
        state_of_incorporation = data.get("stateOfIncorporation", " ")  # Get state of incorporation


        # Iterate through each filing found for this CIK
        for n in range(num_filings):
            current_form = forms[n]

            # Filter: Check if the current form type starts with any relevant prefix
            if not any(str(current_form).startswith(str(ft)) for ft in relevant_form_types):
                continue  # Skip this filing if form type doesn't match

            try:
                # Extract details for this specific filing
                accession_no = accession_numbers[n]
                primary_doc = primary_documents[n]
                filing_date = filing_dates[n]
                report_date = report_dates[n]
                
                # Construct the URL to the primary submission document on EDGAR
                # Accession number needs '-' removed for the URL path component
                accession_no_cleaned = str(accession_no).replace('-', '')
                filing_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession_no_cleaned}/{primary_doc}"

                # Create the dictionary for this filing, matching CSV_INDEX_COLUMNS
                filing_info = {
                    "accession_number": str(accession_no),
                    "cik": str(cik),
                    "sic": str(sic),
                    "company_name": str(company_name),
                    "fiscal_year_end": str(fiscal_year_end),
                    "state_of_incorporation": str(state_of_incorporation),
                    "form_type": str(current_form),
                    "filing_date": str(filing_date),
                    "report_date": str(report_date),
                    "url": filing_url,
                }
                # Add the extracted filing data to the list
                filings_list.append(filing_info)

            except IndexError:
                # Should not happen due to length check, but safeguard
                logger.error(
                    "IndexError processing filing index %d for CIK %s (%s).", n, cik, basename, exc_info=True)
                continue
            except Exception as e:
                # Catch any other unexpected error during the processing of a single filing entry
                logger.error("Unexpected error processing filing index %d (Acc# %s) for CIK %s (%s): %s",
                             n, accession_numbers[n] if n < len(accession_numbers) else 'N/A', cik, basename, e, exc_info=True)
                continue  # Skip this filing and proceed to the next

    except json.JSONDecodeError:
        logger.error("Failed to decode JSON from %s for CIK %s.",
                     file_info, cik or 'Unknown')
    except KeyError as e:
        # Catch if a file listed in 'files' array doesn't exist in the zip
        logger.error("File not found within zip archive referenced by %s (CIK %s): %s",
                     file_info, cik or 'Unknown', e)
    except BadZipFile:
        logger.error(
            "Attempted to process an invalid or corrupted entry %s in the zip file.", file_info)
    except Exception as e:
        # Catch broader errors during file opening or initial processing
        logger.error("An unexpected error occurred processing %s (CIK %s): %s",
                     file_info, cik or 'Unknown', e, exc_info=True)

    return filings_list


def process_submissions_zip(zip_file_path: str, form_types_to_process: Set[str]) -> pd.DataFrame:
    """
    Processes the entire SEC submissions.zip archive file.

    Iterates through each entry in the zip archive, identifies CIK JSON files,
    processes them using `process_single_submission_json` to extract relevant filings,
    collects all results, and returns them as a pandas DataFrame after deduplication.

    Args:
        zip_file_path (str): The path to the downloaded submissions.zip file.
        form_types_to_process (Set[str]): A set of form type prefixes (e.g., {'10-K', '10-Q'})
                                        used to filter filings during JSON processing.

    Returns:
        pd.DataFrame: A DataFrame containing all unique, relevant filings extracted.
                      Columns match `CSV_INDEX_COLUMNS`. Returns an empty DataFrame
                      if the zip file is invalid, not found, or no relevant filings
                      are extracted.
    """
    all_filings: List[Dict[str, Any]] = []
    try:
        with ZipFile(zip_file_path, 'r') as zip_ref:
            # Get list of all files/directories within the zip archive
            file_list = zip_ref.namelist()
            logger.info("Found %d entries in %s.",
                        len(file_list), os.path.basename(zip_file_path))

            # Iterate through each entry with a progress bar
            for file_entry in tqdm(file_list, desc='Processing submissions archive', unit='file', mininterval=0.5):
                # Skip directory entries
                if file_entry.endswith('/'):
                    continue

                # Process the entry if it's a CIK JSON file
                # Filtering by form type happens within this function call
                filings_from_file = process_single_submission_json(
                    file_entry, zip_ref, form_types_to_process)

                # Add any extracted filings to the main list
                if filings_from_file:
                    all_filings.extend(filings_from_file)

    except BadZipFile:
        logger.error(
            "Error: The file %s is not a valid zip archive or is corrupted.", zip_file_path)
        return pd.DataFrame(columns=CSV_INDEX_COLUMNS)
    except FileNotFoundError:
        logger.error("Error: The zip file %s was not found.", zip_file_path)
        return pd.DataFrame(columns=CSV_INDEX_COLUMNS)
    except Exception as e:
        # Catch any other errors during zip file opening or iteration
        logger.error("Error processing zip file %s: %s",
                     zip_file_path, e, exc_info=True)
        # Return empty DataFrame
        return pd.DataFrame(columns=CSV_INDEX_COLUMNS)

    # --- Post-processing after iterating through the zip ---

    if not all_filings:
        logger.warning(
            "No relevant filings found for form types %s in the archive %s.",
            form_types_to_process, os.path.basename(zip_file_path))
        # Return empty if nothing found
        return pd.DataFrame(columns=CSV_INDEX_COLUMNS)

    # Convert the list of dictionaries to a DataFrame
    try:
        df = pd.DataFrame(all_filings)
        logger.info("Extracted %d filings matching form types %s before deduplication.", len(
            df), form_types_to_process)

        # Deduplicate based on accession number (primary key for filings)
        initial_count = len(df)
        df.drop_duplicates(subset=['accession_number'],
                           keep='first', inplace=True)
        dedup_count = len(df)
        if initial_count > dedup_count:
            logger.info("Found %d unique filings after removing %d duplicates based on accession number.",
                        dedup_count, initial_count - dedup_count)
        else:
            logger.info(
                "Found %d unique filings (no duplicates detected based on accession number).", dedup_count)

        # Ensure all standard columns exist (should be guaranteed, but safe check)
        for col in CSV_INDEX_COLUMNS:
            if col not in df.columns:
                logger.warning(
                    "Column '%s' unexpectedly missing after processing. Adding with NA.", col)
                df[col] = pd.NA

        # Return the DataFrame with columns in the standard order
        return df[CSV_INDEX_COLUMNS]

    except Exception as e:
        logger.error(
            "Error creating or deduplicating DataFrame from extracted filings: %s", e, exc_info=True)
        return pd.DataFrame(columns=CSV_INDEX_COLUMNS)  # Return empty on error


# --- Update Index File ---

def update_index_file(index_csv_path: str, force_update: bool, form_types_to_process: Set[str]):
    """
    Manages the local submissions index CSV file (`submissions_index.csv`).

    Downloads the latest `submissions.zip` from the SEC if `force_update` is True
    or if the local index file doesn't exist. Processes the zip archive to extract
    filings matching `form_types_to_process`, merges them with the existing index
    (avoiding duplicates based on 'accession_number'), and saves the updated index.

    Args:
        index_csv_path (str): The path to the local CSV index file.
        force_update (bool): If True, forces download and processing of the SEC index
                             regardless of whether the local file exists or is current.
        form_types_to_process (Set[str]): A set of form type prefixes used to filter
                                        filings during the processing of `submissions.zip`.
    """
    # Determine if an update is needed based on force flag or file existence
    index_exists = os.path.exists(index_csv_path)
    should_update = force_update or not index_exists

    if not should_update:
        logger.info("Index file '%s' already exists and force_update is False. Skipping update.",
                    os.path.basename(index_csv_path))
        return  # Exit if no update needed

    # Log reason for update
    if force_update:
        logger.info(
            "Forcing update of submissions index from SEC (force_update=True)...")
    else:  # Implies index_exists is False
        logger.info("Index file '%s' not found. Downloading and creating index...",
                    os.path.basename(index_csv_path))

    submissions_zip_path: Optional[str] = None
    temp_download_dir: Optional[str] = None  # Track temp dir for cleanup

    try:
        # Step 1: Download the submissions.zip file
        logger.info("Downloading %s...", SUBMISSIONS_URL)
        submissions_zip_path = download_url(
            SUBMISSIONS_URL, SEC_REQUEST_HEADER)

        # Abort if download failed
        if not submissions_zip_path:
            logger.error(
                "Download of submissions.zip failed. Aborting index update.")
            return

        # Store the temporary directory path for later cleanup
        temp_download_dir = os.path.dirname(submissions_zip_path)

        # Step 2: Process the downloaded zip file
        logger.info("Processing downloaded submissions archive: %s",
                    os.path.basename(submissions_zip_path))
        # Extract filings matching the specified form types
        submissions_df = process_submissions_zip(
            submissions_zip_path, form_types_to_process)

        # Handle case where processing yields no relevant data
        if submissions_df.empty:
            logger.warning(
                "No relevant submissions found after processing the archive for form types %s. "
                "Index file will not be updated with new data.", form_types_to_process)
            # If forcing update or creating index, save the empty DF to signify update attempt was made
            if should_update:
                logger.info(
                    "Saving empty DataFrame to %s to reflect update attempt.", index_csv_path)
                save_index_csv(submissions_df, index_csv_path)
            return  # Nothing more to do

        # Step 3: Load existing index (if it exists) to merge
        logger.info("Loading existing index file (if any) to merge results...")
        # Handles non-existence gracefully
        index_df = load_index_csv(index_csv_path)

        # Identify submissions from the new download that are not already in the existing index
        if not index_df.empty and 'accession_number' in index_df.columns:
            # Ensure compatible types (string) for comparison
            index_df['accession_number'] = index_df['accession_number'].astype(
                str)
            submissions_df['accession_number'] = submissions_df['accession_number'].astype(
                str)

            existing_accession_nos = set(index_df['accession_number'].dropna())
            # Filter the newly processed DataFrame to keep only rows whose accession numbers are NOT in the existing set
            new_submissions_df = submissions_df[
                ~submissions_df['accession_number'].isin(
                    existing_accession_nos)
            ].copy()  # Use .copy()
        else:
            # If existing index is empty or invalid, all processed submissions are considered new
            new_submissions_df = submissions_df

        new_count = len(new_submissions_df)

        # Step 4: Save the updated index if new submissions were found
        if new_count > 0:
            logger.info(
                "Found %d new submissions. Appending to index...", new_count)
            # Concatenate the old index DataFrame with the DataFrame of new submissions
            updated_index_df = pd.concat(
                [index_df, new_submissions_df], ignore_index=True)

            # Final deduplication on the combined DataFrame (belt-and-suspenders)
            if 'accession_number' in updated_index_df.columns:
                updated_index_df.drop_duplicates(
                    subset=['accession_number'], keep='first', inplace=True)

            # Save the combined and deduplicated DataFrame
            save_index_csv(updated_index_df, index_csv_path)
        else:
            # No new submissions found
            logger.info("No new submissions found to add to the index.")
            # Original logic: If forcing update AND index didn't exist initially, save the (empty or not) processed df.
            # This ensures an index file is created even if empty on first forced run.
            if force_update and not index_exists:  # Check if index *originally* didn't exist
                logger.info(
                    "Force update on non-existent index: saving processed data.")
                save_index_csv(submissions_df, index_csv_path)
            elif not index_df.empty:
                logger.info("Existing index file remains unchanged.")

    except Exception as e:
        logger.error(
            "An unexpected error occurred during the index update process: %s", e, exc_info=True)

    finally:
        # Cleanup: Remove the temporary directory containing the downloaded zip file
        if temp_download_dir and os.path.exists(temp_download_dir):
            try:
                shutil.rmtree(temp_download_dir, ignore_errors=True)
                logger.info(
                    "Removed temporary download directory: %s", temp_download_dir)
            except OSError as e_clean:
                logger.error(
                    "Error removing temporary directory %s: %s", temp_download_dir, e_clean)
        # Fallback cleanup if only zip path is known (e.g., dir removal failed but zip exists)
        elif submissions_zip_path and os.path.exists(submissions_zip_path):
            try:
                os.remove(submissions_zip_path)
                logger.info("Removed temporary downloaded file: %s",
                            submissions_zip_path)
            except OSError as e_remove:
                logger.error("Error removing temporary file %s: %s",
                             submissions_zip_path, e_remove)


# --- File Downloading Logic (Async) ---

async def download_file_async(session: aiohttp.ClientSession, url: str, save_path: str, user_agent_header: Dict[str, str]) -> Optional[str]:
    """
    Asynchronously downloads a single file using an `aiohttp` session.

    Handles the GET request, checks response status, creates the save directory,
    and writes the file content chunk by chunk. Logs errors and attempts to
    remove partial files on failure.

    Args:
        session (aiohttp.ClientSession): The active `aiohttp` client session.
        url (str): The URL of the file to download.
        save_path (str): The local file system path where the downloaded file
                         should be saved. Directory structure will be created.
        user_agent_header (Dict[str, str]): Dictionary containing the User-Agent header.

    Returns:
        Optional[str]: The `save_path` if the download is successful, otherwise None.
    """
    try:
        # Perform GET request with specified headers and a timeout (original used 60s total)
        async with session.get(url, headers=user_agent_header, timeout=aiohttp.ClientTimeout(total=60)) as response:
            # Raise an exception for bad status codes (4xx or 5xx)
            response.raise_for_status()

            # Ensure the target directory exists before writing the file
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            # Open the local file in binary write mode and write content in chunks
            with open(save_path, 'wb') as file_handle:
                while True:
                    # Read chunks of data (8KB) from the response content stream
                    chunk = await response.content.read(1024 * 8)
                    if not chunk:
                        break  # End of stream
                    file_handle.write(chunk)
            # Download successful
            return save_path

    # Specific exception handling for common network/HTTP issues
    except aiohttp.ClientResponseError as e:
        logger.error("HTTP Error downloading %s: Status %d - %s",
                     url, e.status, e.message)
    except aiohttp.ClientConnectionError as e:
        logger.error("Connection Error downloading %s: %s", url, e)
    except asyncio.TimeoutError:
        logger.error("Timeout Error downloading %s", url)
    # Catch file system errors during makedirs or file writing
    except OSError as e:
        logger.error("OS Error saving file %s from url %s: %s",
                     save_path, url, e)
    # Catch any other unexpected exceptions during the download process
    except Exception as e:
        logger.error("Unexpected error downloading %s to %s: %s",
                     url, save_path, e, exc_info=False)  # exc_info=False for cleaner logs by default

    # --- Cleanup on Failure ---
    # If an exception occurred, attempt to remove any partially created file
    if os.path.exists(save_path):
        try:
            os.remove(save_path)
            logger.debug("Removed incomplete file after error: %s", save_path)
        except OSError as e_del:
            logger.error("Error removing incomplete file %s: %s",
                         save_path, e_del)

    return None  # Return None indicates failure


# Original used Any for Exception type
async def download_and_update_progress(session: aiohttp.ClientSession, url: str, save_path: str, user_agent_header: Dict[str, str], pbar: async_tqdm) -> Tuple[Optional[str], Optional[Any]]:
    """
    Wrapper coroutine for `download_file_async` that updates an asyncio-compatible
    `tqdm` progress bar upon completion (success or failure).

    Args:
        session (aiohttp.ClientSession): The active `aiohttp` client session.
        url (str): The URL of the file to download.
        save_path (str): The local path to save the file.
        user_agent_header (Dict[str, str]): Dictionary for the User-Agent header.
        pbar (async_tqdm): The `tqdm.asyncio` progress bar instance to update.

    Returns:
        Tuple[Optional[str], Optional[Any]]: A tuple containing:
            - The save path (str) if download was successful, otherwise None.
            - The Exception object (or Any) if an error occurred, otherwise None.
              (Matches original return type hint).
    """
    result: Optional[str] = None
    exception: Optional[Any] = None  # Match original type hint
    try:
        # Await the actual download function
        result = await download_file_async(session, url, save_path, user_agent_header)
    except Exception as e:
        # Catch any exception raised by download_file_async or during its execution
        exception = e
        # Error logging is handled within download_file_async
    finally:
        # Ensure the progress bar is updated regardless of outcome
        pbar.update(1)
    return result, exception


async def download_files_concurrently(submissions_to_download: List[Dict], base_data_dir: str, user_agent_header: Dict[str, str], overwrite: bool) -> Tuple[List[str], List[str]]:
    """
    Downloads multiple submission files concurrently using `asyncio` and `aiohttp`.

    Manages concurrent connections (up to `max_concurrent`), applies rate limiting
    (respecting `max_requests_per_second`), checks for existing files (if `overwrite`
    is False), and tracks successes/failures.

    Args:
        submissions_to_download (List[Dict]): A list of dictionaries,
            each representing a submission to download. Expected keys include
            'accession_number', 'form_type', 'filing_date', and 'url'.
        base_data_dir (str): The root directory where downloaded files will be saved
                             (within subdirectories like 'forms/10-K/2023/').
        user_agent_header (Dict[str, str]): Dictionary for the User-Agent header.
        overwrite (bool): If True, existing files will be overwritten. If False,
                          files that already exist at the target path will be skipped.

    Returns:
        Tuple[List[str], List[str]]: A tuple containing two lists:
            - List of accession numbers of successfully downloaded or skipped files.
            - List of accession numbers of failed downloads.
    """
    successful_downloads: List[str] = []
    failed_downloads: List[str] = []
    tasks = []  # List to hold asyncio tasks scheduled for execution

    # --- Concurrency and Rate Limiting Configuration ---
    max_concurrent = 50  # Max simultaneous connections
    max_requests_per_second = 10  # As per SEC guidelines
    request_delay = 1.0 / max_requests_per_second  # Min delay between requests

    # Configure the TCPConnector for aiohttp session to limit concurrent connections
    # Original used ssl=False, maintaining that. Consider potential security implications.
    connector = aiohttp.TCPConnector(limit=max_concurrent, ssl=False)

    # Create the aiohttp session using the configured connector
    # 'async with' ensures the session is properly closed afterwards
    async with aiohttp.ClientSession(connector=connector) as session:
        total_files_to_process = len(submissions_to_download)
        logger.info("Starting concurrent download of up to %d files (Max Concurrent: %d, Rate Limit: %d/sec)...",
                    total_files_to_process, max_concurrent, max_requests_per_second)

        # Initialize asyncio-compatible progress bar
        pbar = async_tqdm(total=total_files_to_process,
                          desc="Downloading Submissions", unit="file", mininterval=0.5)

        last_request_time = time.monotonic()  # Track time for rate limiting

        # --- Schedule Download Tasks ---
        for submission in submissions_to_download:
            # Extract necessary details safely using .get()
            accession_number = submission.get('accession_number')
            form_type = submission.get('form_type')
            filing_date_str = str(submission.get(
                'filing_date', ''))  # Ensure string type
            url = submission.get('url')

            # Basic validation: Skip if essential data for downloading/saving is missing
            if not all([accession_number, form_type, filing_date_str, url]):
                logger.warning(
                    "Skipping submission due to missing essential data (Acc#: %s, Form: %s, Date: %s, URL: %s)",
                    accession_number or 'N/A', form_type or 'N/A', filing_date_str or 'N/A', url or 'N/A')
                # Use a placeholder if accession number is missing for failure tracking
                failed_downloads.append(str(
                    accession_number) if accession_number else f'MISSING_ACCESSION_{len(failed_downloads)}')
                pbar.update(1)  # Update progress bar for skipped item
                continue

            # Determine save path based on form type and year from filing date
            try:
                # Extract year safely, default to 'UnknownYear' on error
                year = filing_date_str.split(
                    '-', maxsplit=1)[0] if '-' in filing_date_str else 'UnknownYear'
                # Basic validation for year format (original didn't have this explicit check)
                if not year.isdigit() or len(year) != 4:
                    raise ValueError("Invalid year format derived from date")
            except (ValueError, IndexError):
                year = 'UnknownYear'
                logger.warning(
                    "Could not parse valid year from filing date '%s' for Acc# %s. Using '%s' for directory.",
                    filing_date_str, accession_number, year)

            # Construct the full save directory path
            save_dir = os.path.join(
                base_data_dir, 'forms', str(form_type), str(year))
            # Assuming primary documents are typically HTML or text.
            doc_filename = f"{accession_number}.html"
            save_path = os.path.join(save_dir, doc_filename)

            # Check if file exists and skip if overwrite is False
            if not overwrite and os.path.exists(save_path):
                # logger.debug("Skipping existing file (overwrite=False): %s", save_path)
                # Count skipped as success
                successful_downloads.append(str(accession_number))
                pbar.update(1)  # Update progress for skipped file
                continue

            # --- Rate Limiting ---
            current_time = time.monotonic()
            time_since_last = current_time - last_request_time
            if time_since_last < request_delay:
                # If time since last request is less than required delay, sleep for the difference
                sleep_duration = request_delay - time_since_last
                await asyncio.sleep(sleep_duration)

            # Update last request time *before* creating the task
            last_request_time = time.monotonic()

            # Create and schedule the download task using the wrapper function
            # asyncio.ensure_future schedules the coroutine to run
            task = asyncio.ensure_future(download_and_update_progress(
                session, url, save_path, user_agent_header, pbar))
            # Store the task and its corresponding accession number for later result processing
            tasks.append((task, str(accession_number)))

        # --- Gather Results ---
        # Wait for all scheduled tasks to complete.
        # `return_exceptions=True` prevents gather from stopping if one task fails,
        # returning the exception object in the results list instead.
        all_results = await asyncio.gather(*[t[0] for t in tasks], return_exceptions=True)

        pbar.close()  # Close the progress bar once all tasks are attempted/completed

        # --- Process Results ---
        for i, result_or_exception in enumerate(all_results):
            # Get the corresponding task future and accession number
            _, accession_number = tasks[i]

            if isinstance(result_or_exception, Exception):
                # If gather returned an exception for this task (e.g., cancellation, internal error in gather)
                logger.warning(
                    "Download task for Acc# %s failed with unhandled gather exception: %s",
                    accession_number, result_or_exception)
                failed_downloads.append(accession_number)
            else:
                # If gather returned the result tuple from download_and_update_progress
                download_result, exception_from_download = result_or_exception
                if exception_from_download is not None or download_result is None:
                    # If the download wrapper reported failure (returned None or exception)
                    # Error is already logged by download_file_async
                    failed_downloads.append(accession_number)
                else:
                    # Download was successful (or skipped earlier)
                    successful_downloads.append(accession_number)

    # Log final summary
    logger.info("Finished concurrent downloads. Successful/Skipped: %d, Failed: %d.",
                len(successful_downloads), len(failed_downloads))
    return successful_downloads, failed_downloads


def trigger_download_submissions(submissions_to_download: List[Dict], cfg: 'Config'):
    """
    Initiates and manages the asynchronous download process for a list of submissions.

    Handles obtaining the asyncio event loop and running the main concurrent
    download coroutine (`download_files_concurrently`).

    Args:
        submissions_to_download (List[Dict]): The list of submission dictionaries
            to be downloaded.
        cfg (Config): The configuration object containing attributes like `data_dir`
                      and `overwrite`.
    """
    if not submissions_to_download:
        logger.info("No submissions queued for download.")
        return

    logger.info("Preparing to download %d submission(s).",
                len(submissions_to_download))

    successful_downloads: List[str] = []
    failed_downloads: List[str] = []

    try:
        # --- Event Loop Handling (Original Logic) ---
        # Attempt to run using asyncio.run(), which handles loop creation/management.
        successful_downloads, failed_downloads = asyncio.run(download_files_concurrently(
            submissions_to_download,
            cfg.data_dir,
            SEC_REQUEST_HEADER,  # Use the globally updated header
            cfg.overwrite
        ))
    except RuntimeError as e:
        # Handle cases where asyncio.run() might fail (e.g., nested calls, specific environments)
        if "cannot be called when another loop is running" in str(e) or "cannot run nested" in str(e):
            logger.warning(
                "Detected existing event loop or nested call. Attempting alternative async execution.")
            try:
                # Try to get the currently running loop
                loop = asyncio.get_running_loop()
                # Run the coroutine in the existing loop
                successful_downloads, failed_downloads = loop.run_until_complete(download_files_concurrently(
                    submissions_to_download, cfg.data_dir, SEC_REQUEST_HEADER, cfg.overwrite
                ))
            except RuntimeError:  # If get_running_loop also fails
                logger.error(
                    "Could not get or use existing event loop. Downloads failed.", exc_info=True)
                # Mark all as failed if loop handling fails
                failed_downloads.extend(
                    [sub.get('accession_number', 'UNKNOWN') for sub in submissions_to_download])
            except Exception as inner_e:  # Catch errors during run_until_complete
                logger.error(
                    "Error during alternative async execution: %s", inner_e, exc_info=True)
                failed_downloads.extend([sub.get('accession_number', 'UNKNOWN') for sub in submissions_to_download if sub.get(
                    'accession_number') not in successful_downloads])

        else:
            # Re-raise other RuntimeErrors
            logger.error(
                "RuntimeError during download execution: %s", e, exc_info=True)
            failed_downloads.extend([sub.get('accession_number', 'UNKNOWN') for sub in submissions_to_download if sub.get(
                'accession_number') not in successful_downloads])

    except Exception as e:
        # Catch any other unexpected errors during the trigger process
        logger.error(
            "An unexpected error occurred triggering the download process: %s", e, exc_info=True)
        # Mark all as failed if trigger setup fails
        failed_downloads.extend([sub.get('accession_number', 'UNKNOWN') for sub in submissions_to_download if sub.get(
            'accession_number') not in successful_downloads])

    # --- Log Summary ---
    if successful_downloads:
        # Original log message
        logger.info("Successfully obtained %d files (downloaded or previously existing).", len(
            successful_downloads))
    if failed_downloads:
        # Log only the first few failed accession numbers for brevity
        failed_sample = [str(f)
                         for f in failed_downloads[:10]]  # Ensure strings
        ellipsis = '...' if len(failed_downloads) > 10 else ''
        logger.warning("Failed to download %d files. Check logs for details on accession numbers: %s%s",
                       len(failed_downloads),
                       ', '.join(failed_sample),
                       ellipsis)

# --- Filtering Logic Based on CSV Index ---


def determine_submissions_list(cfg: 'Config') -> List[Dict]:
    """
    Filters the local submissions index based on configuration (date range, form type).

    Identifies which submissions need to be downloaded, optionally excluding those
    already present locally if `cfg.overwrite` is False. Applies a download limit
    (`cfg.num_doc`) if specified.

    Args:
        cfg (Config): The configuration object with attributes: `data_dir`,
                      `start_date`, `end_date`, `form_type` (list), `overwrite` (bool),
                      and `num_doc` (int, limit).

    Returns:
        List[Dict]: A list of submission dictionaries (from the index) that meet
                    the criteria and potentially need downloading. Returns an empty
                    list if the index is empty, no submissions match, or an error occurs.
    """
    index_csv_path = get_index_csv_path(cfg.data_dir)
    index_df = load_index_csv(index_csv_path)

    if index_df.empty:
        logger.warning(
            "Submissions index is empty or could not be loaded from %s. Cannot determine submissions to download.", index_csv_path)
        return []

    try:
        logger.info("Filtering index from %s to %s for form types: %s",
                    cfg.start_date, cfg.end_date, cfg.form_type)

        # --- Date Filtering ---
        # Convert 'filing_date' to datetime objects, coercing errors; compare date part
        temp_filing_date = pd.to_datetime(
            index_df['filing_date'], errors='coerce').dt.date
        valid_date_mask = temp_filing_date.notna()  # Mask for valid dates

        # Convert config start/end dates to date objects
        try:
            start_dt = pd.to_datetime(cfg.start_date).date()
            end_dt = pd.to_datetime(cfg.end_date).date()
        except ValueError as e:
            logger.error("Invalid start_date ('%s') or end_date ('%s') format in config: %s. Aborting filtering.",
                         cfg.start_date, cfg.end_date, e)
            return []

        # Create date range mask (inclusive)
        date_mask = (temp_filing_date >= start_dt) & (
            temp_filing_date <= end_dt) & valid_date_mask

        # --- Form Type Filtering ---
        # Ensure form_type list from config contains non-empty strings
        config_form_types = [str(ft).strip() for ft in cfg.form_type if ft]
        if not config_form_types:
            logger.warning(
                "No valid form types specified in configuration. No submissions will be selected.")
            return []
        # Create mask for rows where 'form_type' is in the configured list
        form_mask = index_df['form_type'].astype(str).isin(
            config_form_types)  # Ensure comparison with strings

        # --- Apply Filters ---
        filtered_df = index_df[date_mask & form_mask].copy()  # Use .copy()
        logger.info(
            "Found %d submissions matching date and form criteria.", len(filtered_df))

    except KeyError as e:
        logger.error(
            "Filtering error: Index CSV is missing required column: %s.", e)
        return []
    except Exception as e:
        logger.error("Error during filtering process: %s.", e, exc_info=True)
        return []

    if filtered_df.empty:
        logger.info("No submissions match the specified filter criteria.")
        return []

    # --- Check for Existing Files (if overwrite is False) ---
    submissions_to_download_df: pd.DataFrame
    if not cfg.overwrite:
        logger.info(
            "Checking for already downloaded files (overwrite is False)...")
        rows_to_keep_indices = []  # Store indices of rows whose files are missing
        exists_count = 0

        # Check if necessary columns exist for path construction (Original didn't explicitly check url here)
        required_check_cols = ['form_type', 'filing_date', 'accession_number']
        if not all(col in filtered_df.columns for col in required_check_cols):
            logger.error(
                "Index CSV is missing required columns for checking existing files: %s. "
                "Cannot exclude existing files; all filtered submissions will be targeted.", required_check_cols)
            submissions_to_download_df = filtered_df  # Target all if columns missing
        else:
            # Iterate through the filtered DataFrame to check each file's existence
            for index, row in filtered_df.iterrows():
                # Safely get values needed to construct the path
                form_type_val = row.get('form_type')
                filing_date_val = str(row.get('filing_date', ''))
                accession_num_val = row.get('accession_number')

                # Skip if essential info for path is missing in this row
                if not all([form_type_val, filing_date_val, accession_num_val]):
                    logger.warning(
                        "Row index %d missing data for path check (Acc#: %s). Assuming file needs download.", index, accession_num_val or 'N/A')
                    rows_to_keep_indices.append(index)
                    continue

                # Construct the expected local path (Original logic)
                try:
                    year_val = filing_date_val.split(
                        '-', maxsplit=1)[0] if '-' in filing_date_val else 'UnknownYear'
                    if not year_val.isdigit() or len(year_val) != 4:
                        raise ValueError("Invalid year")
                except (ValueError, IndexError):
                    year_val = 'UnknownYear'
                    # Logged previously if parsing failed

                # Original logic assumed .html extension for downloaded files
                expected_path = os.path.join(cfg.data_dir, 'forms', str(
                    form_type_val), str(year_val), f"{accession_num_val}.html")

                # Check if the file exists at the expected path
                if not os.path.exists(expected_path):
                    # Add index if file is missing
                    rows_to_keep_indices.append(index)
                else:
                    exists_count += 1  # Increment count of existing files

            # Select only the rows whose files are missing (or had missing data)
            submissions_to_download_df = filtered_df.loc[rows_to_keep_indices]
            logger.info("%d submissions remain after excluding %d already existing files.",
                        len(submissions_to_download_df), exists_count)
    else:
        # If overwrite is True, target all filtered submissions
        submissions_to_download_df = filtered_df
        logger.info(
            "Overwrite flag is set. All %d filtered submissions will be targeted for download.", len(submissions_to_download_df))

    # --- Apply Limit (num_doc) ---
    # cfg.num_doc = -1 (or None in original config) means no limit
    limit = cfg.num_doc
    # Original code checked for None or >= 0. Assuming -1 from config means no limit.
    if limit is not None and limit >= 0:
        current_count = len(submissions_to_download_df)
        if current_count > limit:
            logger.info("Applying limit: Downloading the first %d of %d targeted submissions.",
                        limit, current_count)
            # Select the top 'limit' rows
            submissions_to_download_df = submissions_to_download_df.head(limit)
        else:
            # Limit is greater than or equal to the number of files, no limiting needed
            logger.info("Limit (num_doc=%d) is >= targeted submissions (%d). No limit applied.",
                        limit, current_count)

    # --- Convert Final DataFrame to List of Dictionaries ---
    # This is the format expected by the download functions
    submissions_list = submissions_to_download_df.to_dict('records')
    logger.info("Final list contains %d submissions to download.",
                len(submissions_list))
    return submissions_list


# --- Configuration Handling using config.ini Only ---

CONFIG_FILE = "config.ini"  # Configuration file path/name


def load_config() -> Optional[dict]:
    """
    Loads configuration settings from the `config.ini` file.

    Parses the [settings] section. Returns None if the file doesn't exist,
    is invalid, or lacks the [settings] section.

    Returns:
        Optional[dict]: A dictionary containing configuration values if successful.
                        Keys: 'email', 'company', 'data_dir', 'start_date',
                        'end_date', 'form_type' (list), 'last_update',
                        'overwrite' (bool), 'num_doc' (int), 'log_level'.
                        Returns None on failure.
    """
    config = configparser.ConfigParser()
    if os.path.exists(CONFIG_FILE):
        try:
            config.read(CONFIG_FILE, encoding='utf-8')  # Specify encoding
            if 'settings' in config:
                cfg_section = config['settings']
                # Safely get values, providing defaults from original code
                form_type_str = cfg_section.get('form_type', "10-K")
                # Split and strip form types, filter out empty strings
                form_types = [ft.strip()
                              for ft in form_type_str.split(',') if ft.strip()]

                # Parse num_doc, handling potential non-integer values gracefully
                try:
                    num_doc_val = cfg_section.getint('num_doc', -1)
                except ValueError:
                    logger.warning(
                        "Invalid value for 'num_doc' in config.ini. Using default -1 (no limit).")
                    num_doc_val = -1

                return {
                    'email': cfg_section.get('email', "your.email@example.com"),
                    'company': cfg_section.get('company', "Your Company Name"),
                    'data_dir': cfg_section.get('data_dir', "./data"),
                    'start_date': cfg_section.get('start_date', DEFAULT_START_DATE),
                    'end_date': cfg_section.get('end_date', DEFAULT_END_DATE),
                    'form_type': form_types,
                    # Default to very old date
                    'last_update': cfg_section.get('last_update', date.min.strftime("%Y-%m-%d")),
                    # Handles True/False, 1/0 etc.
                    'overwrite': cfg_section.getboolean('overwrite', False),
                    'num_doc': num_doc_val,
                    # Ensure uppercase
                    'log_level': cfg_section.get('log_level', "INFO").upper()
                }
            else:
                # Use print as logging might not be ready
                print(
                    f"Warning: Config file '{CONFIG_FILE}' found but missing [settings] section.")
                return None
        except configparser.Error as e:
            print(f"Error parsing config file '{CONFIG_FILE}': {e}")
            return None
        except Exception as e:
            print(f"Unexpected error reading config file '{CONFIG_FILE}': {e}")
            return None
    else:
        # Config file does not exist
        return None


def save_config(cfg: dict):
    """
    Saves the provided configuration dictionary to the `config.ini` file.

    Overwrites the existing file or creates a new one under the [settings] section.

    Args:
        cfg (dict): The configuration dictionary to save.
    """
    config = configparser.ConfigParser()
    try:
        # Prepare dictionary for saving, ensuring correct types/formats
        settings_to_save = {
            'email': cfg.get('email', "your.email@example.com"),
            'company': cfg.get('company', "Your Company Name"),
            'data_dir': cfg.get('data_dir', "./data"),
            'start_date': cfg.get('start_date', DEFAULT_START_DATE),
            'end_date': cfg.get('end_date', DEFAULT_END_DATE),
            # Join list of form types back into a comma-separated string
            'form_type': ','.join(cfg.get('form_type', ['10-K'])),
            'last_update': cfg.get('last_update', date.today().strftime("%Y-%m-%d")),
            # Convert boolean/int back to string for configparser
            'overwrite': str(cfg.get('overwrite', False)),
            'num_doc': str(cfg.get('num_doc', -1)),
            'log_level': cfg.get('log_level', "INFO")
        }
        config['settings'] = settings_to_save

        # Write the configuration to the file
        with open(CONFIG_FILE, 'w', encoding='utf-8') as configfile:
            config.write(configfile)
        # Use print as logging might not be ready during initial save
        print(f"Configuration saved to {CONFIG_FILE}")

    except Exception as e:
        print(f"Error saving configuration to {CONFIG_FILE}: {e}")


def prompt_for_value(prompt: str, default: str) -> str:
    """
    Helper function to prompt the user for input with a default value shown.

    Args:
        prompt (str): The message to display to the user.
        default (str): The default value to use if the user enters nothing.

    Returns:
        str: The value entered by the user (stripped), or the default value.
    """
    # Display prompt including the default value hint
    inp = input(f"{prompt} [{default}]: ")
    # Return stripped input or default if input is empty/whitespace
    return inp.strip() if inp.strip() else default


class Config:
    """
    Simple class to hold configuration values read from file or user prompts.

    Attributes are populated by `process_config`. Includes runtime flag `force_update`.
    """
    # Define attributes for clarity and potential type checking
    email: str
    company: str
    data_dir: str
    start_date: str
    end_date: str
    form_type: List[str]
    last_update: str
    overwrite: bool
    num_doc: int
    log_level: str
    force_update: bool  # Runtime flag, not saved/loaded from config.ini directly


def process_config() -> Config:
    """
    Loads configuration from `config.ini`. If missing/invalid, prompts the user,
    saves the new config, and forces an index update. If config exists, checks
    `last_update` date and prompts user to update index if outdated.

    Returns:
        Config: An object containing all configuration values and the `force_update`
                flag indicating if the index should be updated this run.
    """
    cfg_dict = load_config()  # Attempt to load from file
    config_obj = Config()  # Create an instance to hold the final config

    if cfg_dict is None:
        # --- Config file not found or invalid: Prompt user ---
        print("Config file 'config.ini' not found or invalid. Please enter configuration values.")
        print("(Press Enter to use default values shown in brackets).")

        # Prompt for each required value
        config_obj.email = prompt_for_value(
            "Enter your email address (for SEC User-Agent)", "your.email@example.com")
        config_obj.company = prompt_for_value(
            "Enter your company/organization name (for SEC User-Agent)", "Your Company Name")
        config_obj.data_dir = prompt_for_value(
            "Enter directory to store data and logs", "./data")
        config_obj.start_date = prompt_for_value(
            "Enter start date for filtering (YYYY-MM-DD)", DEFAULT_START_DATE)
        config_obj.end_date = prompt_for_value(
            "Enter end date for filtering (YYYY-MM-DD)", DEFAULT_END_DATE)
        form_type_input = prompt_for_value(
            "Enter form types (comma-separated, e.g., 10-K,10-Q)", "10-K")
        config_obj.form_type = [ft.strip()
                                for ft in form_type_input.split(',') if ft.strip()]
        # Original code didn't prompt for log level, used default INFO
        config_obj.log_level = "INFO"  # Default log level for first run

        # Set defaults for non-prompted values on first run
        config_obj.last_update = date.today().strftime(
            "%Y-%m-%d")  # Set last update to today
        config_obj.overwrite = False
        config_obj.num_doc = -1  # No limit by default

        # Set force_update flag for the first run
        config_obj.force_update = True

        # Prepare dictionary to save the new configuration
        cfg_dict_to_save = {
            'email': config_obj.email,
            'company': config_obj.company,
            'data_dir': config_obj.data_dir,
            'start_date': config_obj.start_date,
            'end_date': config_obj.end_date,
            'form_type': config_obj.form_type,  # save_config handles list -> str
            'last_update': config_obj.last_update,
            'overwrite': config_obj.overwrite,
            'num_doc': config_obj.num_doc,
            'log_level': config_obj.log_level
        }
        save_config(cfg_dict_to_save)  # Save the newly entered config
        print("\nConfiguration saved to config.ini.")
        print("The submissions index will be downloaded and processed for this first run.")

    else:
        # --- Config file loaded successfully ---
        print(f"Loaded configuration from {CONFIG_FILE}.")
        # Populate the Config object from the loaded dictionary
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

        # Check if the index needs updating based on the last_update date
        try:
            last_update_date_obj = datetime.strptime(
                config_obj.last_update, "%Y-%m-%d").date()
        except ValueError:
            # Use print as logging might not be ready
            print(
                f"Warning: Invalid date format for 'last_update' in config.ini: '{config_obj.last_update}'. Assuming update is needed.")
            # Treat invalid date as very old, prompting for update
            last_update_date_obj = date.min

        current_date_obj = date.today()

        # Prompt user to update if index is outdated
        if last_update_date_obj < current_date_obj:
            response = input(
                f"\nSubmissions index was last updated on {config_obj.last_update}. "
                f"Do you want to download the latest index from the SEC? (y/N): ")
            if response.strip().lower() == 'y':
                config_obj.force_update = True
                # Update the last_update date in the object and save it back to config
                config_obj.last_update = current_date_obj.strftime("%Y-%m-%d")
                # Update the dict as well
                cfg_dict['last_update'] = config_obj.last_update
                save_config(cfg_dict)  # Save the updated last_update date
                print("Index update scheduled for this run.")
            else:
                config_obj.force_update = False
                print("Skipping index update for this run.")
        else:
            # Index is up-to-date according to the config file
            config_obj.force_update = False
            print(
                f"Index is up-to-date (last update recorded: {config_obj.last_update}).")

    # Ensure data directory exists after config processing (original didn't have this)
    # Adding it as a good practice, but noting it's an addition.
    try:
        os.makedirs(config_obj.data_dir, exist_ok=True)
        logger.debug("Ensured data directory exists: %s", config_obj.data_dir)
    except OSError as e:
        # Use print as logging might not be ready if this fails early
        print(
            f"Warning: Could not create data directory '{config_obj.data_dir}': {e}")

    return config_obj

# --- Main Execution ---


def main():
    """
    Main execution function for the EDGAR Downloader script.

    Orchestrates the process: config loading/prompting, logging setup,
    SEC header update, index update (optional), filtering, and downloading.
    """
    # --- Configuration ---
    # process_config handles loading/prompting/saving and returns a Config object
    # It also prints status messages to the console during interaction.
    cfg = process_config()

    # --- Logging Setup ---
    # Setup logging using the configured directory and level
    setup_logging(DEFAULT_LOG_DIR, DEFAULT_LOG_FILENAME, cfg.log_level)

    # --- Script Start Logging ---
    logger.info("%s Script Execution Started %s", "=" * 30, "=" * 30)
    logger.info("Using configuration:")
    logger.info("  - Email: %s", cfg.email)
    logger.info("  - Company: %s", cfg.company)
    logger.info("  - Data Directory: %s",
                os.path.abspath(cfg.data_dir))  # Log absolute path
    logger.info("  - Start Date: %s", cfg.start_date)
    logger.info("  - End Date: %s", cfg.end_date)
    logger.info("  - Form Type(s): %s", cfg.form_type)
    logger.info("  - Force Index Update: %s", cfg.force_update)
    logger.info("  - Overwrite Existing Files: %s", cfg.overwrite)
    logger.info("  - Download Limit (num_doc): %s",
                cfg.num_doc if cfg.num_doc >= 0 else "None")
    logger.info("  - Log Level: %s", cfg.log_level)
    logger.info("-" * 60)  # Separator

    # --- Create SEC Header ---
    # Create the User-Agent header required by SEC EDGAR and assign it globally
    global SEC_REQUEST_HEADER
    SEC_REQUEST_HEADER = create_sec_header(cfg)

    # --- Step 1: Update Submissions Index ---
    index_csv_path = get_index_csv_path(cfg.data_dir)
    logger.info(
        "Step 1: Checking and potentially updating the submissions index file (%s)...",
        os.path.basename(index_csv_path))
    # Pass the set of form types for efficient filtering during zip processing
    update_index_file(index_csv_path, cfg.force_update, set(cfg.form_type))
    logger.info("Index update process complete.")

    # --- Step 2: Filter Submissions ---
    logger.info(
        "Step 2: Determining list of submissions to download based on index and filters...")
    submissions_to_download = determine_submissions_list(cfg)

    # --- Step 3: Download Submissions ---
    if submissions_to_download:
        logger.info("Step 3: Starting download process for %d submissions...", len(
            submissions_to_download))
        trigger_download_submissions(submissions_to_download, cfg)
        # Original code didn't have a log message after trigger_download finished
    else:
        logger.info(
            "Step 3: No submissions met the criteria for download after filtering and checking existing files.")

    # --- Script End Logging ---
    logger.info("%s Script Execution Finished %s", "=" * 30, "=" * 30)


# --- Entry Point ---
if __name__ == "__main__":
    # Ensure the script runs the main function when executed directly
    main()
