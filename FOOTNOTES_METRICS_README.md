# Footnotes Metrics Processing

This document describes how to use `step3_footnotes_metrics.py` to calculate text metrics for footnotes stored in a PostgreSQL database.

## Overview

The `step3_footnotes_metrics.py` script retrieves footnotes text from a PostgreSQL database, calculates comprehensive text metrics using spaCy, TextBlob, VADER sentiment analysis, and 23 dictionary-based metrics, then stores the results in a new table called `footnotes_metrics`.

## Prerequisites

1. **Database Setup**: Ensure you have a PostgreSQL database with a table containing footnotes text. The table should have:
   - `textblock_id` (Primary Key): Unique identifier for each footnote
   - `readable_text`: The footnote text content to analyze

2. **Dependencies**: All required Python packages from `requirements.txt` must be installed:
   ```bash
   pip install -r requirements.txt
   ```

3. **spaCy Model**: The English language model for spaCy:
   ```bash
   python -m spacy download en_core_web_sm
   ```

## Configuration

Update your `config.ini` file with the following sections:

### Database Configuration
```ini
[database]
host = localhost
port = 5432
user = postgres
password = your_password
dbname = edgar
```

### Footnotes Configuration
```ini
[footnotes]
source_table = allnotesfacts08052025_cstat_final
target_table = footnotes_metrics
batch_size = 100
# record_limit: Number of records to process in this run
# Use -1 or 0 to process all records, or any positive number to limit
# Examples: 50000 (default), 1000 (testing), -1 (all records)
record_limit = 50000
```

Where:
- `source_table`: Name of the table containing footnotes text (default: "allnotesfacts08052025_cstat_final")
- `target_table`: Name of the table where metrics will be stored (default: "footnotes_metrics")
- `batch_size`: Number of records to process before saving to database (default: 100)
- `record_limit`: Maximum number of records to process in this run:
  - **Positive integer** (e.g., 50000, 1000, 500): Process exactly that many records
  - **-1 or 0**: Process all available unprocessed records (unlimited)
  - **Default**: 50000 records per run

## Usage

Run the script from the command line:

```bash
python step3_footnotes_metrics.py
```

The script will:

1. **Load Configuration**: Read database settings and processing parameters from `config.ini`
2. **Connect to Database**: Establish connection using the configured database parameters
3. **Create Target Table**: Automatically create the `footnotes_metrics` table if it doesn't exist
4. **Load NLP Models**: Initialize spaCy English model for text processing
5. **Load Dictionaries**: Load 23 financial and business term dictionaries from the `dictionaries/` folder
6. **Identify Unprocessed Records**: Query for footnotes that haven't been processed yet (limited by `record_limit`)
7. **Process Records**: Calculate metrics using multiprocessing for efficiency (up to 24 workers)
8. **Save Results**: Store metrics in batches to the target table with conflict resolution
9. **Progress Tracking**: Display real-time progress bar and logging information

### Processing Features

- **Configurable Limits**: Control how many records to process per run
- **Incremental Processing**: Only processes unprocessed records (avoids duplicates)
- **Parallel Processing**: Uses multiple CPU cores for faster processing
- **Batch Saving**: Saves results in configurable batches for memory efficiency
- **Error Resilience**: Individual record failures don't stop the entire process
- **Resume Capability**: Can be interrupted and restarted safely

## Output Table Structure

The `footnotes_metrics` table contains the following columns:

### Basic Metrics
- `textblock_id`: Primary key linking to source footnote
- `omitted`: Flag indicating if content appears to be omitted (0 or 1)
- `sentence_count`: Number of sentences
- `word_count`: Total word count
- `unique_words`: Number of unique words
- `stop_words`: Number of stop words

### Readability Scores
- `flesch_reading_ease`: Flesch Reading Ease score
- `smog_index`: SMOG readability index
- `gunning_fog`: Gunning Fog index
- `dale_chall_readability_score`: Dale-Chall readability score

### Sentiment Scores
- `textblob_polarity`: TextBlob polarity score (-1 to 1)
- `textblob_subjectivity`: TextBlob subjectivity score (0 to 1)
- `vader_neg`: VADER negative sentiment score
- `vader_neu`: VADER neutral sentiment score
- `vader_pos`: VADER positive sentiment score
- `vader_compound`: VADER compound sentiment score

### Dictionary-Based Counts
Word counts for 23 financial and business dictionaries:

**Loughran-McDonald Financial Dictionaries:**
- `lm_positive`, `lm_negative`: Positive/negative sentiment words
- `lm_uncertainty`: Uncertainty-related terms
- `lm_litigious`: Litigation and legal terms  
- `lm_constraining`: Constraining language terms
- `lm_modal`: General modal words
- `lm_weak_modal`, `lm_moderate_modal`, `lm_strong_modal`: Modal word strength categories

**Human Capital Dictionaries:**
- `hc`: General human capital terms
- `hc_development`: Development and training terms
- `hc_diversity`: Diversity and inclusion terms
- `hc_engagement_culture`: Employee engagement and culture
- `hc_health_benefit`: Health and benefits terms
- `hc_pay`: Compensation and pay-related terms
- `hc_retention_recruitment`: Retention and recruitment terms
- `hc_safety`: Workplace safety terms
- `hc_talents`: Talent management terms

**Industry-Specific Dictionaries:**
- `covid`, `covid_limit`: COVID-19 related terms
- `forward_looking`: Forward-looking statement terms
- `rd_merkley`: Research and development terms (Merkley dictionary)
- `steffen_derivatives`: Financial derivatives terms (Steffen dictionary)

### Sentence-Level Counts
Similar to word counts but counting sentences containing the terms (suffixed with `_sentence`)

### Metadata
- `processed_at`: Timestamp when the record was processed

## Performance Considerations

1. **Multiprocessing**: The script uses up to 24 CPU cores for parallel processing
2. **Batch Processing**: Records are processed and saved in configurable batches (default: 100)
3. **Incremental Processing**: Only unprocessed records are analyzed (avoids reprocessing)
4. **Memory Management**: Large texts are handled efficiently through spaCy optimization
5. **Configurable Limits**: Process any number of records per run (50,000 default, unlimited with -1)
6. **Database Optimization**: Uses `ON CONFLICT DO NOTHING` for efficient duplicate handling

## Configuration Options

### Record Limit Examples

```ini
# Process exactly 1,000 records (for testing)
record_limit = 1000

# Process exactly 50,000 records (default)
record_limit = 50000

# Process all available records (unlimited)
record_limit = -1

# Process all available records (unlimited alternative)
record_limit = 0
```

### Performance Tuning

```ini
# Increase batch size for faster processing (uses more memory)
batch_size = 500

# Decrease batch size for lower memory usage
batch_size = 50
```

## Error Handling

- **Database Errors**: Connection issues and SQL errors are logged and handled gracefully
- **Processing Errors**: Individual record failures don't stop the entire process
- **Resource Management**: NLP models and dictionaries are loaded once and shared across workers

## Logging

Detailed logs are written to `logs/step3_footnotes_metrics.log` with information about:
- Configuration settings and record limits
- Database connection status
- Dictionary loading progress (23 dictionaries)
- Processing progress with real-time statistics
- Error details and recovery information
- Performance metrics and timing
- Final processing summary

### Sample Log Output

```
2025-08-08 16:34:51 - INFO - Configuration Details:
2025-08-08 16:34:51 - INFO -   - Record Limit: 500
2025-08-08 16:34:51 - INFO -   - Batch Size: 100
2025-08-08 16:34:51 - INFO - Successfully loaded 23 dictionaries
2025-08-08 16:34:53 - INFO - Found 500 unprocessed footnote records.
2025-08-08 16:34:53 - INFO - Starting metrics calculation for 500 footnote records using up to 24 workers.
2025-08-08 16:36:12 - INFO - Records processed and saved successfully: 500
2025-08-08 16:36:12 - INFO - Total execution time: 80.58 seconds
```

## Resume Capability

The script can be safely interrupted and restarted. It will automatically:
- Skip already processed records
- Continue from where it left off
- Maintain data integrity

## Example Usage

### 1. Database Setup

Ensure your database has the source footnotes table:
```sql
-- Example table structure
CREATE TABLE allnotesfacts08052025_cstat_final (
    textblock_id VARCHAR PRIMARY KEY,
    readable_text TEXT,
    -- other columns...
);
```

### 2. Configuration

Update `config.ini` with your database credentials and processing preferences:

```ini
[database]
host = localhost
port = 5432
user = postgres
password = your_password
dbname = edgar

[footnotes]
source_table = allnotesfacts08052025_cstat_final
target_table = footnotes_metrics
batch_size = 100
record_limit = 50000  # Or -1 for unlimited
```

### 3. Run Processing

```bash
# Standard processing with configured limit
python step3_footnotes_metrics.py

# The script will show progress like:
# Processing Footnotes: 100%|████████████| 50000/50000 [06:09<00:00, 135.31record/s]
```

### 4. Different Processing Scenarios

**Test with small batch:**
```ini
record_limit = 100
```

**Process all remaining records:**
```ini
record_limit = -1
```

**Large production run:**
```ini
record_limit = 1000000
batch_size = 500
```

### 5. Query Results

```sql
-- Check processing results
SELECT COUNT(*) FROM footnotes_metrics;

-- Sample of metrics data
SELECT 
    textblock_id,
    word_count,
    sentence_count,
    flesch_reading_ease,
    textblob_polarity,
    lm_positive,
    lm_negative,
    processed_at
FROM footnotes_metrics 
LIMIT 10;

-- Find footnotes with high uncertainty
SELECT textblock_id, lm_uncertainty, readable_text
FROM footnotes_metrics fm
JOIN allnotesfacts08052025_cstat_final src USING(textblock_id)
WHERE lm_uncertainty > 10
ORDER BY lm_uncertainty DESC
LIMIT 5;
```

### 6. Monitoring Progress

The script provides real-time monitoring:
- **Console**: Progress bar with processing speed
- **Logs**: Detailed information in `logs/step3_footnotes_metrics.log`
- **Database**: Query `footnotes_metrics` table for completed records

### 7. Performance Optimization

For large datasets (3M+ records):
- Use `record_limit` to process in manageable chunks
- Increase `batch_size` for faster processing (if you have sufficient RAM)
- Monitor system resources during processing
- Run during off-peak hours for database performance

The script will process footnotes with configurable limits and provide comprehensive text analytics for downstream analysis and research. With the new configurable record limit feature, you can easily process any number of records - from small test batches to the entire 3+ million record dataset.

## Recent Updates

- **Configurable Record Limits**: Added `record_limit` parameter to control processing volume
- **Enhanced Logging**: Improved logging with configuration details and processing statistics  
- **Progress Tracking**: Real-time progress bar showing processing speed
- **Error Resilience**: Better error handling and recovery capabilities
- **Performance Optimization**: Multi-core processing with up to 24 workers
- **Dictionary Support**: Support for 23 specialized financial and business dictionaries
