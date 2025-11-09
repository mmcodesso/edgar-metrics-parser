# -*- coding: utf-8 -*-
"""
Text Analysis and Metrics Module

This module provides functions for preprocessing textual data extracted from HTML documents
(potentially SEC filings) and calculating various metrics, including readability scores,
sentiment analysis, basic text statistics, and dictionary-based word counts.

It leverages libraries such as spaCy, NLTK, TextBlob, VADER, Textstat, Gensim,
BeautifulSoup, and Textacy.

Core functionalities include:
- HTML cleaning and text extraction.
- Text preprocessing (lowercasing, punctuation removal, number handling, stopword removal, stemming/lemmatization).
- Calculation of readability scores (Flesch, SMOG, Gunning Fog, Dale-Chall).
- Sentiment analysis using TextBlob and VADER.
- Basic text statistics (word count, sentence count, syllable count, etc.).
- Dictionary-based word and n-gram counting.
"""

import logging
import os
import re
import string
from glob import glob
from typing import Any, Dict, Optional, Set, Tuple


import spacy
from bs4 import BeautifulSoup
from spacy.tokens import Doc
import textstat
from textacy.extract import ngrams
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Obtain a logger instance specific to this module.
# Assumes the calling application configures logging handlers and levels.
logger = logging.getLogger(__name__)

# --- Constants ---

# Regex for detecting numbers, allowing for commas and decimals
DETECT_NUMBERS_IN_TEXT = r'[\d.,]*\d+'
# Regex for detecting title numbers like "1. ", "2. " etc.
DETECT_TITLE_NUMBER = r"\d+\.\s"
# Comprehensive regex for detecting and removing various numerical/date/code patterns
# that often represent non-prose elements in financial documents.
# NOTE: This regex is complex and may require tuning based on specific document types.
# It aims to remove dates, codes, legal references, accounting standards, etc.
REMOVE_PATTERNS_REGEX = r"(?i)[iI]n\s\d+,\s\d+\sand\s\d+|\d+[\/:\-]\d+[\/:\-\s]*[\dAaPpMm]*|\w+\s\d+[\,]\s\d+|due\s\d+|((January|February|March|April|May|June|July|August|September|October|November|December)\s*\d+\s*\d+)|\d+\sNotes|((January|February|March|April|May|June|July|August|September|October|November|December)\s*\d+)|\d+ and \d+ Notes|during the \d+|[Ii]n\s\d+\sand\s\d+|[Ii]n\s\d+|[dD]uring\s\d+|(19|[2][0-9])\d{2}|[Nn]ote[s]* \d+[,and\s\d+]*[\s!\"#&\'()*+,-./:—;<=>?@[\\\]\^_`{\|}~]|[Ll]evel\s+\d+[\s!\"#&\'()*+,-.\/:—;<=>?@[\\\]\^_`{\|}~]?|[({\[]*\d+[\sto\d\-)}\]]*[Qq]uarter[\ss!\"”#&\'()*+,-./:—;<=>?@[\\\]\^_`{\|}~]*|[({\[]*\d+[\sto\d\-)}\]]*[Mm]onth[\ss!\"”#&\'()*+,-./:—;<=>?@[\\\]\^_`{\|}~]*|[({\[]*\d+[\sto\d\-)}\]]*[Yy]ear[\ss!\"#&\'()*+,-./:—;<=>?@[\\\]\^_`{\|}~]*|[Ss]ection[\ss!\"”#&\'()*+,-./:—;<=>?@[\\\]\^_`{\|}~]*\d+[()[\]{}a-zA-Z\d]*[,and\s\d]+[()[\]{}a-zA-Z\d]*|[({\[]*\d+[\sto\d\-)}\]]*[Dd]ay[\ss!\"”#&\'*+,-./:—;<=>?@[\\\]\^_`{\|}~]*|([Ff]orm|[Rr]ule) [a-zA-Z\d]+-[a-zA-Z\d]+|401\(k\)|[U.S.|US]+ Patent No. \d+,\d+,\d+[ and,\d+]+|([Cc]ase [Nn]o|Case Number)[.\s]+[a-zA-Z\d#]+[-a-zA-Z\d#]+|[Ii]nternal [Rr]evenue [Cc]ode [Ss]ection[s ]+[,and \d+]+|(ASC|Accounting Standards Codification)[\sTopic]*\d+[\ss!\"#&\'()*+,-./:—;<=>?@[\\\]\^_`{\|}~]*\d+|\(\$\d+s\)|\s\d\)|\s\d\.[^\d]|[Yy]ear[\ss!\"#&\'*+,-./:—;<=>?@[\\\]\^_`{\|}~]*\d+|[Mm]onth[\ss!\"”#&\'*+,-./:—;<=>?@[\\\]\^_`{\|}~]*\d+|[Dd]ay[\ss!\"”#&\'*+,-./:—;<=>?@[\\\]\^_`{\|}~]*\d+|[Qq]uarter[\ss!\"”#&\'*+,-./:—;<=>?@[\\\]\^_`{\|}~]*\d+|\d{1,4} [\w\s]{1,20}(?:street|st|avenue|ave|road|rd|highway|hwy|square|sq|trail|trl|drive|dr|court|ct|park|parkway|pkwy|circle|cir|boulevard|blvd)\W?(?=\s|$)|\b\d{5}(?:[-\s]\d{4})?\b|([Cc]hapter|[Tt]opic|SFAS|Unit|docket number|[Cc]iv[.]{0,1})\s+\d+[\s!\"#&\'()*+,-.\/:—;<=>?@[\\\]\^_`{\|}~]*\d*|[a-zA-Z]+\d+|\([1-4]\)|\n[1-3]\n"
# Regex to remove leftover HTML tag fragments (potentially unsafe, use with caution)
REMOVE_LEFTOVER_TAGS = r"""[ !\"#$%&\'()*+,-.\/:;<=>?@[\\\]\^_`{\|}~\w]*\">"""
# Regex to remove superscript tags and their content
REMOVE_SUPERSCRIPT_TAG = r"<sup>.+?</sup>"

# Define punctuation to keep during initial cleaning steps if desired
PUNCTUATION_TO_KEEP = '.-,'
# Create translation table for removing punctuation *except* those to keep
PUNCTUATION_TO_REMOVE = ''.join(
    c for c in string.punctuation if c not in PUNCTUATION_TO_KEEP)
PUNCTUATION_TRANSLATOR = str.maketrans('', '', PUNCTUATION_TO_REMOVE)

# --- spaCy Model Loading ---

_NLP_MODEL = None  # Cache for loaded spaCy model


def load_nlp_model(model_name: str = 'en_core_web_sm', max_length: int = 10000000) -> spacy.language.Language:
    """
    Loads and caches a spaCy language model.

    Increases the maximum document length to handle potentially large filings.
    Avoids reloading the model on subsequent calls.

    Args:
        model_name: The name of the spaCy model to load (e.g., 'en_core_web_sm').
        max_length: The maximum length (number of characters) for documents
                    processed by this model.

    Returns:
        The loaded spaCy language model object.

    Raises:
        ImportError: If spaCy or the specified model is not installed.
        IOError: If the model data cannot be loaded.
    """
    global _NLP_MODEL
    if _NLP_MODEL is None:
        try:
            logger.info("Loading spaCy model '%s'...", model_name)
            # Disable components not strictly needed for this script's analysis for performance
            _NLP_MODEL = spacy.load(model_name, disable=[
                                    'ner', 'entity_linker', 'textcat', 'entity_ruler'])
            _NLP_MODEL.max_length = max_length
            logger.info("spaCy model '%s' loaded successfully.", model_name)
        except ImportError:
            logger.critical(
                "spaCy library or model '%s' not found. Please install: pip install spacy && python -m spacy download %s", model_name, model_name)
            raise
        except IOError:
            logger.critical(
                "Could not load spaCy model '%s'. Ensure it is downloaded.", model_name)
            raise
    return _NLP_MODEL

# --- Text Preprocessing Functions ---


def get_readable_text_from_html(raw_html: Optional[str]) -> str:
    """
    Extracts plain text content from an HTML string using BeautifulSoup.

    Handles potential encoding issues, removes <br> tags appropriately,
    and attempts to reconstruct paragraphs. Normalizes whitespace.

    Args:
        raw_html: The raw HTML content as a string.

    Returns:
        The extracted plain text, or an empty string if input is None or invalid.
    """
    if not raw_html:
        return ""

    try:
        decoded_html = raw_html  # Use raw_html directly

        soup = BeautifulSoup(decoded_html, 'lxml')  # Use lxml for performance

        # Replace <br> tags with spaces to avoid words running together
        for br in soup.find_all('br'):
            br.replace_with(" ")

        # Extract text, using a space separator to handle inline elements better
        text_content = soup.get_text(separator=' ')

        # Normalize whitespace (remove extra spaces, newlines, tabs)
        cleaned_text = re.sub(r'\s+', ' ', text_content).strip()

        # Remove non-printable characters more carefully
        # Keep basic printable ASCII + common extended chars if needed, or filter strictly
        cleaned_text = ''.join(
            filter(lambda x: x in string.printable, cleaned_text))

        return cleaned_text

    except Exception as e:
        logger.error(
            "Error extracting readable text from HTML: %s", e, exc_info=True)
        return ""


def remove_html_tables(html_content: str, remove_numeric_dense: bool = True, density_threshold: float = 0.1) -> str:
    """
    Removes <table> elements from an HTML string, optionally based on numeric density.

    Iteratively finds and removes <table>...</table> blocks using simplified string finding.
    This version directly removes the entire table block without checking density,
    as the density check was complex and potentially unreliable with simple string finding.

    Args:
        html_content: The HTML string to process.
        remove_numeric_dense: (Parameter kept for signature consistency but not used in this simplified logic).
        density_threshold: (Parameter kept for signature consistency but not used in this simplified logic).

    Returns:
        The HTML string with table blocks removed.
    """
    processed_html = html_content
    processed_lower = processed_html.lower()  # Lowercase once for searching
    start_idx = processed_lower.find("<table")

    while start_idx != -1:
        # Find the corresponding end tag (case-insensitive search)
        # This simplified approach assumes non-nested tables or correctly nested ones.
        # It might fail on complex, malformed HTML with deeply nested or overlapping tables.
        end_idx = processed_lower.find("</table>", start_idx)

        if end_idx == -1:
            # No matching end tag found, could be malformed HTML.
            # Remove the rest of the string from the start tag? Or log and stop?
            # logger.warning(
            #     "Malformed HTML? Unmatched <table> tag starting near index %d. Stopping table removal.", start_idx)
            break  # Stop processing tables

        # Remove the entire table block
        # 8 is len("</table>")
        processed_html = processed_html[:start_idx] + \
            processed_html[end_idx + 8:]
        processed_lower = processed_html.lower()  # Update lowercased version
        # Find the next table start tag in the modified string
        start_idx = processed_lower.find("<table")

    return processed_html


def clean_extracted_text(text: str) -> str:
    """
    Applies a series of cleaning steps to extracted plain text.

    - Removes specific patterns defined in REMOVE_PATTERNS_REGEX.
    - Removes punctuation (except specified characters like '.', '-', ',').
    - Removes leftover HTML tag fragments.
    - Converts to lowercase.
    - Normalizes whitespace.

    Args:
        text: The plain text string to clean.

    Returns:
        The cleaned text string.
    """
    if not text:
        return ""
    try:
        # Remove complex patterns first
        cleaned = re.sub(REMOVE_PATTERNS_REGEX, ' ', text)
        # Remove title number if present at the start
        # Make regex non-capturing and handle potential start-of-string
        cleaned = re.sub(r"^\s*\d+\.\s+", '', cleaned,
                         count=1)  # Updated regex
        # Remove punctuation using the pre-defined translator
        cleaned = cleaned.translate(PUNCTUATION_TRANSLATOR)
        # Attempt to remove leftover tag fragments (use cautiously)
        # This regex might be too broad or inefficient
        # cleaned = re.sub(REMOVE_LEFTOVER_TAGS, ' ', cleaned)
        # Convert to lowercase
        cleaned = cleaned.lower()
        # Normalize whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned
    except Exception as e:
        logger.error("Error during text cleaning: %s", e, exc_info=True)
        return text  # Return original text on error


# --- Text Metrics Calculation Functions ---
def calculate_readability_indices(
    text_input: Any
) -> Dict[str, Optional[float]]:
    """
    Evaluates the readability of a provided text corpus using multiple standard indices.

    This function accepts either a plain string or a pre-processed spaCy Document object.
    It computes the Flesch Reading Ease, Gunning Fog Index, SMOG Index, and the
    Dale-Chall Readability Score. The function utilizes the 'textstat' library
    for these calculations.

    Args:
        text_input: The textual material for analysis, provided as either a
                    standard Python string (`str`) or a spaCy Document object
                    (`spacy.tokens.Doc`).

    Returns:
        A dictionary mapping the names of the readability indices (as strings)
        to their corresponding calculated scores (as floats). If the input
        is invalid (e.g., empty string, incorrect type) or if a calculation
        error occurs, the function returns None for the affected score(s).
        The keys are: 'flesch_reading_ease', 'gunning_fog', 'smog_index',
        'dale_chall_readability_score'.

    Raises:
        TypeError: If the `text_input` is not of type `str` or `spacy.tokens.Doc`.
        ImportError: If the 'textstat' library is not installed.
        Exception: Catches and reports potential errors from the 'textstat' library
                   during calculation, returning None for scores in case of failure.
    """
    if isinstance(text_input, Doc):
        text_content = text_input.text
    elif isinstance(text_input, str):
        text_content = text_input
    else:
        raise TypeError(
            "Invalid input type. The function requires a string or a spaCy Doc object."
        )

    # Validate that the extracted text content is not null or merely whitespace.
    if not text_content or text_content.isspace():
        return {
            'flesch_reading_ease': None,
            'gunning_fog': None,
            'smog_index': None,
            'dale_chall': None
        }

    results: Dict[str, Optional[float]] = {
        'flesch_reading_ease': None,
        'gunning_fog': None,
        'smog_index': None,
        'dale_chall': None
    }

    try:
        # Compute the Flesch Reading Ease score.
        results['flesch_reading_ease'] = textstat.flesch_reading_ease(
            text_content)

        # Compute the Gunning Fog Index.
        results['gunning_fog'] = textstat.gunning_fog(text_content)

        # Compute the SMOG Index.
        # Note: SMOG typically requires a minimum number of sentences (e.g., 30)
        # for reliable results. 'textstat' attempts to handle shorter texts.
        results['smog_index'] = textstat.smog_index(text_content)

        # Compute the Dale-Chall Readability Score.
        # This index relies on a predefined list of common words.
        results['dale_chall'] = textstat.dale_chall_readability_score(
            text_content)

    except Exception as e:
        # Capture potential errors during textstat calculations (e.g., division by zero for very short texts).
        print(
            f"An unexpected error occurred during readability computation: {e}")
        # Return dictionary with None values, as results are unreliable.
        return results

    return results


def calculate_sentiment(text: str) -> Dict[str, Optional[float]]:
    """
    Calculates sentiment scores using TextBlob and VADER.

    Args:
        text: The input text.

    Returns:
        A dictionary containing TextBlob polarity and subjectivity,
        and VADER negative, neutral, positive, and compound scores.
        Returns None for scores if calculation fails.
    """
    if not text:
        return {  # Return default Nones for empty text
            "blob_polarity": None, "blob_subjectivity": None,
            "vader_neg": None, "vader_neu": None, "vader_pos": None, "vader_compound": None
        }

    sentiment = {
        "blob_polarity": None, "blob_subjectivity": None,
        "vader_neg": None, "vader_neu": None, "vader_pos": None, "vader_compound": None,
    }
    # TextBlob Sentiment
    try:
        # Consider processing in chunks if text is very large, though TextBlob is usually robust
        blob = TextBlob(text)
        # Ensure results are serializable (float)
        sentiment["blob_polarity"] = float(round(blob.sentiment.polarity, 4))
        sentiment["blob_subjectivity"] = float(
            round(blob.sentiment.subjectivity, 4))
    except Exception as e:
        logger.error("TextBlob sentiment analysis failed: %s",
                     e, exc_info=True)
        # Keep scores as None

    # VADER Sentiment
    try:
        analyzer = SentimentIntensityAnalyzer()
        # VADER generally handles large text well, but chunking could be added if needed
        vs = analyzer.polarity_scores(text)
        # Ensure results are serializable (float)
        # Default to 0.0 if key missing
        sentiment["vader_neg"] = float(vs.get('neg', 0.0))
        sentiment["vader_neu"] = float(vs.get('neu', 0.0))
        sentiment["vader_pos"] = float(vs.get('pos', 0.0))
        sentiment["vader_compound"] = float(vs.get('compound', 0.0))
    except Exception as e:
        logger.error("VADER sentiment analysis failed: %s", e, exc_info=True)
        # Keep scores as None

    return sentiment

# --- Dictionary Analysis Functions ---


def load_dictionary_file(file_path: str) -> Set[str]:
    """
    Loads a dictionary (one word/phrase per line) from a file into a set.

    Args:
        file_path: The path to the dictionary file.

    Returns:
        A set containing the words/phrases from the dictionary, lowercased.

    Raises:
        FileNotFoundError: If the file_path does not exist.
        IOError: If the file cannot be read.
        Exception: For other unexpected errors during file processing.
    """
    logger.debug("Loading dictionary from: %s", file_path)
    dictionary = set()
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:  # Added errors='ignore'
            for line_num, line in enumerate(f, 1):
                # Strip whitespace, check if non-empty, convert to lowercase
                term = line.strip()
                if term:  # Only add non-empty terms
                    dictionary.add(term.lower())
        logger.info("Loaded %d unique terms from dictionary: %s",
                    len(dictionary), os.path.basename(file_path))
        return dictionary
    except FileNotFoundError:
        logger.error("Dictionary file not found: %s", file_path)
        raise
    except IOError as e:
        logger.error("IOError reading dictionary file %s: %s", file_path, e)
        raise
    except Exception as e:
        # Catch other potential errors during file reading/processing
        logger.error("Unexpected error processing dictionary file %s: %s",
                     file_path, e, exc_info=True)
        raise  # Re-raise the exception


def load_dictionaries_from_path(dir_path: str) -> Dict[str, Set[str]]:
    """
    Loads all .txt dictionary files from a specified directory.

    Args:
        dir_path: The path to the directory containing dictionary files.

    Returns:
        A dictionary where keys are the dictionary names (derived from filenames
        without extension) and values are the sets of words/phrases. Returns empty
        dict if dir_path is invalid or no .txt files are found/loadable.
    """
    logger.info("Attempting to load dictionaries from directory: %s", dir_path)
    dictionaries: Dict[str, Set[str]] = {}

    if not os.path.isdir(dir_path):
        logger.error(
            "Provided dictionary path is not a valid directory: %s", dir_path)
        return dictionaries  # Return empty dict

    search_pattern = os.path.join(dir_path, '*.txt')
    try:
        dictionary_files = glob(search_pattern)
        if not dictionary_files:
            logger.warning(
                "No .txt files found in dictionary directory: %s", dir_path)
            return dictionaries  # Return empty if no files found

        logger.info("Found %d potential dictionary files.",
                    len(dictionary_files))
        for file_path in dictionary_files:
            try:
                # Derive dictionary name from filename (e.g., "LM_Negative.txt" -> "LM_Negative")
                dict_name = os.path.splitext(os.path.basename(file_path))[0]
                dictionaries[dict_name] = load_dictionary_file(file_path)
            except (FileNotFoundError, IOError, Exception) as load_err:
                # Log error from load_dictionary_file but continue with others
                logger.warning(
                    "Skipping dictionary file '%s' due to loading error: %s", file_path, load_err)
                continue  # Continue to next file

    except Exception as e:
        # Catch errors during glob or directory iteration
        logger.error("Error scanning dictionary directory %s: %s",
                     dir_path, e, exc_info=True)
        # Return potentially partially loaded dictionaries

    if not dictionaries:
        logger.warning(
            "No dictionaries were successfully loaded from directory: %s", dir_path)

    return dictionaries


def get_max_ngram_length(dictionaries: Dict[str, Set[str]]) -> int:
    """
    Determines the maximum number of words in any phrase across all loaded dictionaries.

    This is used to set the upper limit for n-gram generation.

    Args:
        dictionaries: A dictionary of loaded dictionaries (name -> set of words/phrases).

    Returns:
        The maximum n-gram length needed (minimum 1). Returns 1 if dictionaries is empty or error occurs.
    """
    max_len = 1  # Default to 1 (unigrams)
    if not dictionaries:
        return max_len  # Return default if no dictionaries

    try:
        for dictionary_terms in dictionaries.values():
            if not dictionary_terms:
                continue  # Skip empty dictionaries
            for phrase in dictionary_terms:
                if not phrase:
                    continue  # Skip empty phrases within a dictionary
                # Count words by splitting on whitespace
                phrase_len = len(phrase.split())
                if phrase_len > max_len:
                    max_len = phrase_len
    except Exception as e:
        logger.error("Error determining max n-gram length: %s", e)
        return 1  # Return default on error

    logger.debug(
        "Maximum n-gram length required for dictionaries: %d", max_len)
    return max_len


def count_dictionary_terms(
    doc: Doc,
    dictionaries: Dict[str, Set[str]],
    max_ngram_len: int
) -> Tuple[Dict[str, int], Dict[str, int], Dict[Tuple[str, str], int]]:
    """
    Counts occurrences of dictionary terms (unigrams and n-grams) within a spaCy Doc.

    Also counts the number of sentences containing at least one term from each dictionary.

    Args:
        doc: The spaCy Doc object to analyze.
        dictionaries: A dictionary where keys are dictionary names and values are
                      sets of lowercased terms (words/phrases).
        max_ngram_len: The maximum n-gram length to consider, based on the dictionaries.

    Returns:
        A tuple containing:
        - term_counts (Dict[str, int]): Total count of term occurrences for each dictionary.
        - sentence_counts (Dict[str, int]): Count of sentences containing terms for each dictionary.
        - specific_term_counts (Dict[Tuple[str, str], int]): Count of each specific term found,
          keyed by (dictionary_name, term).
    """
    # Initialize counts for all provided dictionaries
    term_counts = {name: 0 for name in dictionaries}
    sentence_counts = {name: 0 for name in dictionaries}
    specific_term_counts: Dict[Tuple[str, str], int] = {}

    if not doc or not dictionaries or max_ngram_len < 1:
        # Log warning if inputs are invalid for processing
        if not doc:
            logger.warning(
                "Dictionary counting skipped: Invalid spaCy Doc object provided.")
        if not dictionaries:
            logger.warning(
                "Dictionary counting skipped: No dictionaries provided.")
        if max_ngram_len < 1:
            logger.warning(
                "Dictionary counting skipped: Max n-gram length is less than 1.")
        return term_counts, sentence_counts, specific_term_counts

    # Ensure ngram range is valid
    ngram_range = tuple(range(1, max_ngram_len + 1))

    try:
        # Check if sentence boundaries are detected, otherwise treat doc as one sentence
        sentences = list(doc.sents)
        if not sentences:
            # If no sentences detected (e.g., short text or pipeline issue), treat the whole doc as one sentence
            sentences = [doc[:]]  # Create a Span covering the whole doc
            logger.debug(
                "No sentence boundaries detected, processing entire document as one sentence for dictionary counting.")

        for sent in sentences:
            # Track if dict term found in this sentence
            sentence_found_in = {name: False for name in dictionaries}

            # Generate n-grams for the current sentence (or the whole doc if no sents)
            try:
                # Generate ngrams using textacy. Pass the Span object directly.
                # Filter out ngrams containing only punctuation or spaces if needed
                sentence_ngrams_list = list(
                    ngrams(sent, ngram_range, min_freq=1))
                # Convert ngrams (Spans) to lowercased text strings
                sentence_ngrams_texts = [
                    ngram.text.lower() for ngram in sentence_ngrams_list if ngram.text.strip()]

            except Exception as ngram_e:
                logger.error(
                    "Error generating n-grams for sentence: %s. Skipping sentence.", ngram_e, exc_info=True)
                continue  # Skip to the next sentence if ngram generation fails

            # Check each generated n-gram against each dictionary
            for ngram_text in sentence_ngrams_texts:
                # Basic check if the ngram is meaningful (optional, depends on cleaning)
                # if not ngram_text or ngram_text.isspace(): continue

                for dict_name, dictionary_terms in dictionaries.items():
                    # Efficient check using set membership
                    if ngram_text in dictionary_terms:
                        term_counts[dict_name] += 1
                        term_key = (dict_name, ngram_text)  # Create tuple key
                        specific_term_counts[term_key] = specific_term_counts.get(
                            term_key, 0) + 1
                        sentence_found_in[dict_name] = True

            # Increment sentence counts for dictionaries where a term was found in this sentence
            for dict_name, found in sentence_found_in.items():
                if found:
                    sentence_counts[dict_name] += 1

    except Exception as e:
        logger.error(
            "Error during dictionary term counting process: %s", e, exc_info=True)
        # Return potentially partial counts accumulated before the error

    return term_counts, sentence_counts, specific_term_counts


# --- Main Processing Orchestration ---

def analyze_text_metrics(
    text: str,
    nlp_model: spacy.language.Language,
    dictionaries: Optional[Dict[str, Set[str]]] = None
) -> Dict[str, Any]:
    """
    Performs comprehensive analysis on a text string, calculating various metrics.

    Args:
        text: The plain text content to analyze. Should be cleaned beforehand if necessary.
        nlp_model: The loaded spaCy language model.
        dictionaries: Optional dictionary of term sets for dictionary analysis.

    Returns:
        A dictionary containing all calculated metrics. Returns an empty dictionary
        if input text is empty or basic NLP processing fails.
    """
    results: Dict[str, Any] = {}  # Explicit type hint
    if not text:
        logger.warning("analyze_text_metrics called with empty text.")
        return results  # Return empty dict

    # 1. Basic spaCy processing (Sentences, Words)
    # Calculation of syllables and difficult words depends on this step.
    logger.debug("Starting spaCy processing...")
    doc: Optional[Doc] = None  # Initialize doc to None
    omitted = 0
    sentence_count = 0
    word_count = 0
    unique_words = 0
    stop_words = 0
    try:
        # Process text using the provided NLP model
        doc = nlp_model(text)
        sentences = list(doc.sents)
        sentence_count = len(sentences) if sentences else (
            1 if text.strip() else 0)  # Handle cases with no detected sentences
        word_count = sum(
            1 for token in doc if not token.is_punct and not token.is_space)
        unique_words = len(
            set(token.text.lower() for token in doc if not token.is_punct and not token.is_space))
        stop_words = sum(
            1 for token in doc if token.is_stop and not token.is_punct and not token.is_space)
        
        # Check for omitted content
        if word_count <= 30: #assume omitted if very few words, May need tuning
            omitted_keywords = ['omitted', 'not applicable','none','not required','no response required']
            text_lower = text.lower()
            if any(keyword in text_lower for keyword in omitted_keywords):
                omitted = 1

        # Store basic counts immediately
        results["omitted"] = omitted
        results["sentence_count"] = sentence_count
        results["word_count"] = word_count
        results["unique_words"] = unique_words
        results["stop_words"] = stop_words
               
        logger.debug("Basic counts: Sentences=%d, Words=%d",
                     sentence_count, word_count)

    except Exception as e:
        logger.error(
            "CRITICAL Error during initial spaCy processing: %s. Aborting metrics calculation for this text.", e, exc_info=True)
        # If basic processing fails, cannot proceed with most metrics
        return {}  # Return empty dict to signal failure

    # 2. Readability Scores (Depend on counts)
    logger.debug("Calculating readability scores...")
    readability = calculate_readability_indices(text)
    results.update(readability)  # Add readability scores to results
    logger.debug("Readability scores added.")

    # 3. Sentiment Analysis
    logger.debug("Calculating sentiment scores...")
    sentiment = calculate_sentiment(text)
    results.update(sentiment)  # Add sentiment scores to results
    logger.debug("Sentiment scores added.")

    # 4. Dictionary Analysis (if dictionaries provided and doc was created)
    if dictionaries and doc:  # Check if doc object exists
        logger.debug("Performing dictionary analysis...")
        try:
            max_ngram = get_max_ngram_length(dictionaries)
            term_counts, sentence_counts, specific_term_counts = count_dictionary_terms(
                doc, dictionaries, max_ngram
            )
            # Add dictionary counts to results, prefixing keys for clarity
            for dict_name, count in term_counts.items():
                # More descriptive key
                results[f"{dict_name}"] = count
            for dict_name, count in sentence_counts.items():
                # More descriptive key
                results[f"{dict_name}_sentence"] = count

            logger.debug("Dictionary analysis complete.")
        except Exception as e:
            logger.error("Error during dictionary analysis: %s",
                         e, exc_info=True)
            # Add placeholder keys to indicate dictionary analysis failure
            for dict_name in dictionaries:
                results[f"{dict_name}"] = None
                results[f"{dict_name}_sentence"] = None

    # logger.info("Text analysis completed for this item.")
    return results
