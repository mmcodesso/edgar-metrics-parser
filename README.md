# EDGAR Filing Analysis Pipeline

## Overview

This project provides a suite of Python scripts designed to automate the download, extraction, and analysis of specific data from EDGAR filings obtained from the U.S. Securities and Exchange Commission (SEC). The pipeline comprises three main steps: downloading relevant filings based on configuration, extracting designated items from these filings, and calculating various textual metrics on the extracted content.

## About This Repository

This repository contains the Python code accompanying the paper:

**"Textual Financial Data Repository and Python Code for Machine Learning, AI, and Textual Analyses: Major Sections from 10-K, 10-Q, and Financial Statement Notes"**

### Data and Resources

The processed data and additional resources are available at: **[https://www.analytext.com/](https://www.analytext.com/)**

### Citation

If you use this code or the associated data in your research, please cite:

```
Codesso, Mauricio and Hoitash, Rani and Hoitash, Udi, Textual Financial Data Repository 
and Python Code for Machine Learning, AI, and Textual Analyses: Major Sections from 10-K, 
10-Q, and Financial Statement Notes (April 10, 2025). Available at SSRN: 
https://ssrn.com/abstract=5212626 or http://dx.doi.org/10.2139/ssrn.5212626
```

## Features

* **Automated Downloading:** Downloads EDGAR submissions based on user-defined criteria in `config.ini`, including form types and date ranges.
* **Index Management:** Creates and maintains a local index (`submissions_index.idx`) of downloaded filings, avoiding duplicate downloads.
* **Concurrent Operations:** Utilizes `asyncio` and `aiohttp` for efficient, rate-limited downloading  and `asyncio` for concurrent extraction processing. Multiprocessing is used for parallel metric calculation.
* **Targeted Extraction:** Extracts specific items (e.g., Item 1, 1A, 7 for 10-K; Part 1 Item 2, Part 2 Item 1A for 10-Q) from filing documents.
* **Textual Analysis:** Calculates a range of metrics on extracted text, including readability scores, sentiment analysis, and dictionary-based term frequencies.
* **Configuration Driven:** Leverages a central `config.ini` file for managing operational parameters across the pipeline.
* **Robust Logging:** Implements detailed logging for monitoring progress and diagnosing issues in each step.
* **Incremental Processing:** The metrics calculation step saves results incrementally, allowing resumption after interruptions.

## Requirements

* Python 3.7+
* Dependencies listed in `requirements.txt`. These include libraries such as `pandas`, `aiohttp`, `beautifulsoup4`, `spacy`, `nltk`, `textstat`, `vaderSentiment`, `fuzzywuzzy`, and `tqdm`.

## Setup Instructions

Follow these instructions within your terminal or command prompt, navigating to the project's root directory first.

1.  **Create a Virtual Environment:** Isolate project dependencies by creating a virtual environment.
    * On macOS/Linux:
        ```bash
        python3 -m venv venv
        source venv/bin/activate
        ```
    * On Windows:
        ```bash
        python -m venv venv
        .\venv\Scripts\activate
        ```
    *(Replace `venv` with your preferred environment name if desired)*

2.  **Install Dependencies:** Install all required Python packages using pip and the provided requirements file.
    ```bash
    pip install -r requirements.txt
    ```
    *(Ensure your virtual environment is active before running this command)*

3.  **Download SpaCy Model:** The metrics calculation step requires a spaCy language model. Download the recommended English model:
    ```bash
    python -m spacy download en_core_web_sm
    ```

34. Configure `config.ini`:

* **Option A (Recommended):** Run the script once (`python edgar_downloader.py`). If `config.ini` does not exist, the script will prompt you to enter the necessary configuration values and create the file for you.
* **Option B (Manual):** Create a file named `config.ini` in the same directory as the script with the following structure:

    ```ini
    [settings]
    # Required: Your email for the SEC User-Agent header
    email = your.email@example.com
    # Required: Your company/organization name for the SEC User-Agent header
    company = Your Company Name
    # Required: Directory to store the index, logs, and downloaded forms
    data_dir = ./data
    # Required: Start date for filtering submissions (YYYY-MM-DD)
    start_date = 2025-01-01
    # Required: End date for filtering submissions (YYYY-MM-DD)
    end_date = 2025-12-31
    # Required: Comma-separated list of form types (e.g., 10-K, 10-Q)
    form_type = 10-K,10-Q
    # Optional: Set to True to re-download files even if they exist locally
    overwrite = False
    # Optional: Limit the number of documents to download (-1 or omit for no limit)
    num_doc = -1
    # Optional: Logging level (DEBUG, INFO, WARNING, ERROR)
    log_level = INFO
    # Internal: Stores the date the index was last updated (YYYY-MM-DD). The script manages this.
    last_update = 2025-01-01
    ```

    **Important:** You **must** provide a valid email and company/organization name for the `User-Agent` header, as required by the SEC's fair access policy.

## Execution Pipeline

Execute the scripts sequentially from the project's root directory. Ensure the virtual environment is active.

1.  **Step 1: Download Filings**
    * **Command:**
        ```bash
        python step1_downloader.py
        ```
    * **Functionality:** This script manages the downloading of EDGAR submissions. It first checks the `config.ini` file. If the configuration indicates the local submissions index (`submissions_index.idx`) is outdated or missing, it downloads the bulk submissions file (`submissions.zip`) from the SEC. It processes this archive, extracts metadata for filings matching the configured form types, and merges this information into the local CSV index, avoiding duplicates. Subsequently, it filters this index based on the configured date range and form types. Finally, it identifies filings that are required locally (respecting the `overwrite` setting) and downloads the corresponding submission files concurrently using `asyncio` and `aiohttp`, adhering to SEC rate limits (10 requests/second). Downloaded files are organized into subdirectories within the specified `data_dir` based on form type and year (e.g., `data/forms/10-K/2023/`). Logging tracks the entire process.

2.  **Step 2: Extract Items**
    * **Command:**
        ```bash
        python step2_extract.py
        ```
    * **Functionality:** This script processes the filing documents downloaded in Step 1. It identifies relevant local filing files (`.htm`/`.html`) within the `data_dir/forms/` structure. For each file, it determines the form type (10-K or 10-Q) and uses dedicated helper functions (`functions/extract_items_10k.py`, `functions/extract_items_10q.py`) to parse the HTML content using `BeautifulSoup`. These functions attempt to locate and extract the text for specific items (Item 1, 1A, 7 for 10-K; Part 1 Item 2, Part 2 Item 1A for 10-Q) using a prioritized strategy (HREF anchors, then fuzzy text matching). The extracted plain text content for each item is then saved into separate `.txt` files. These output files are organized within a new `extract` subdirectory in the `data_dir`, structured by form type, item number, and year (e.g., `data/extract/10-K/item1A/2023/`). The script utilizes `asyncio` to perform file reading and extraction concurrently, managed by a semaphore to limit simultaneous operations based on the `max_workers` configuration.

3.  **Step 3: Calculate Metrics**
    * **Command:**
        ```bash
        python step3_metrics.py
        ```
    * **Functionality:** This script calculates various textual metrics for the item files extracted in Step 2. It first identifies which extracted `.txt` files (located under `data_dir/extract/`) require processing by comparing against entries in the existing metrics output file (`edgar_metrics.csv` by default, located in `data_dir/metrics/`) to avoid redundant calculations. It loads necessary resources, including a spaCy language model (e.g., `en_core_web_sm`) and potentially custom dictionaries (from the `dictionaries` folder), once in the main process. Using a `ProcessPoolExecutor`, it distributes the processing of individual text files across multiple CPU cores for parallel execution. Each worker process receives the pre-loaded NLP model and dictionaries and utilizes functions from `functions/metrics_items.py` to analyze the text. Calculated metrics include readability scores (Flesch, Gunning Fog, SMOG, Dale-Chall), sentiment scores (TextBlob, VADER), and counts based on the loaded dictionaries (term frequency, sentence frequency). Results for each file, potentially joined with metadata from the `submissions_index.idx`, are appended incrementally to the output CSV file (`edgar_metrics.csv`), ensuring progress is saved even if the script is interrupted.

4.  **Step 4: Load Metrics into PostgreSQL**
    * **Command:**
        ```bash
        python step4_load_db.py
        ```
    * **Functionality:** Reads the `edgar_metrics.csv` file produced in Step&nbsp;3, loads the corresponding item text extracted in Step&nbsp;2, and inserts the combined data into a PostgreSQL table. Connection details are read from the `[database]` section of `config.ini`. The table includes an additional column called `readable_text` containing the plain text of each item.

## Output Structure

The pipeline generates outputs within the specified `data_dir`, typically organized as follows:

```
<data_dir>/
|
├── logs/    # Log files for each step
│   ├── step1_downloader.log
│   ├── step2_extract.log
│   └── step3_metrics.log
|
├── index/   # Index file
│   └── submissions_index.idx
|
├── forms/   # Raw downloaded filings
│   ├── 10-K/
│   │   └── <YEAR>/
│   │       └── <ACCESSION_NUM>.html
│   └── 10-Q/
│       └── <YEAR>/
│           └── <ACCESSION_NUM>.html
|
├── extract/  # Extracted item text files
│   ├── 10-K/
│   │   ├── item1/
│   │   │   └── <YEAR>/
│   │   │       └── <ACCESSION_NUM>.txt
│   │   ├── item1A/
│   │   │   └── <YEAR>/
│   │   │       └── <ACCESSION_NUM>.txt
│   │   └── item7/
│   │       └── <YEAR>/
│   │           └── <ACCESSION_NUM>.txt
│   └── 10-Q/
│       ├── part-1-item2/
│       │   └── <YEAR>/
│       │       └── <ACCESSION_NUM>.txt
│       └── part-2-item1a/
│           └── <YEAR>/
│               └── <ACCESSION_NUM>.txt
|
└── metrics/   # Calculated metrics
└── edgar_metrics.csv
```

## SEC API Rate Limits

The script enforces the following SEC API limits:
- Maximum 10 requests per second
- User-Agent header with contact information is required

## License  
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
