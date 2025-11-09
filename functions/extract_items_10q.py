# -*- coding: utf-8 -*-
"""
Provides functions to extract specific items from SEC 10-Q filing documents.

This module focuses on extracting the textual content for:
- Part 1, Item 2: Management's Discussion and Analysis of Financial Condition and
                   Results of Operations (MD&A)
- Part 2, Item 1A: Risk Factors

It employs techniques similar to the 10-K extraction module, including:
- Exact keyword matching for identifying potential item labels.
- Fuzzy string matching for more robust label identification against known variations.
- Methods to find section boundaries using both hyperlink anchors (HREF method)
  and tag content matching (Fuzzy method).

The primary function, `extract_all_items_10q`, orchestrates the extraction process,
attempting the HREF method first and falling back to the Fuzzy method if necessary.

Note: This module relies on 'beautifulsoup4' and 'fuzzywuzzy'. It uses the standard
Python 'logging' module and expects the calling application to configure logging.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
from fuzzywuzzy import fuzz
from bs4 import BeautifulSoup

from functions.metrics_items import remove_html_tables, get_readable_text_from_html,clean_extracted_text

# Obtain a logger instance specific to this module
logger = logging.getLogger(__name__)

# Type alias for label checking functions
LabelCheckFunc = Callable[[Optional[str], bool], bool]

# --- Constants for Fuzzy Matching Thresholds (10-Q Specific) ---
# Adjust these ratios based on observed variations in 10-Q filings.
# Using values similar to 10-K for shared concepts like MD&A and Risk Factors as a starting point.

# Part 1, Item 2 (MD&A) related thresholds
FUZZY_RATIO_P1_ITEM2 = 92
FUZZY_RATIO_P1_ITEM2_MGMT_DISC = 92
FUZZY_RATIO_P1_MGMT_DISC_FULL = 90
FUZZY_RATIO_P1_MGMT_DISC_SHORT = 90

# Part 1, Item 3 (Quantitative and Qualitative Disclosures About Market Risk) - Used as end marker
FUZZY_RATIO_P1_ITEM3 = 91
FUZZY_RATIO_P1_ITEM3_QUANT_QUAL = 91

# Part 1, Item 4 (Controls and Procedures) - Used as end marker
FUZZY_RATIO_P1_ITEM4 = 90
FUZZY_RATIO_P1_ITEM4_CONTROLS = 90

# Part 2, Item 1 (Legal Proceedings) - Used as end marker
FUZZY_RATIO_P2_ITEM1 = 92
FUZZY_RATIO_P2_ITEM1_LEGAL = 94

# Part 2, Item 1A (Risk Factors) related thresholds
FUZZY_RATIO_P2_ITEM1A = 91
FUZZY_RATIO_P2_ITEM1A_RISK = 91
FUZZY_RATIO_P2_RISK_FACTORS = 90

# Part 2, Item 2 (Unregistered Sales of Equity Securities...) - Used as end marker
FUZZY_RATIO_P2_ITEM2 = 90
FUZZY_RATIO_P2_ITEM2_UNREGISTERED = 92

# Part 2, Item 3 (Defaults Upon Senior Securities) - Used as end marker
FUZZY_RATIO_P2_ITEM3 = 90
FUZZY_RATIO_P2_ITEM3_DEFAULTS = 90

# --- Helper Function for Text Cleaning ---


def _clean_tag_text(tag_text: Optional[str]) -> str:
    """
    Cleans text extracted from HTML tags for more reliable matching.

    Performs normalization by converting to lowercase, replacing newlines and
    non-breaking spaces with standard spaces, removing specific problematic
    characters, and standardizing whitespace.

    Args:
        tag_text: The raw text content from an HTML tag.

    Returns:
        The cleaned and normalized text string, or an empty string if input is None.
    """
    if not tag_text:
        return ""
    try:
        cleaned = tag_text.lower()
        cleaned = cleaned.replace("\n", " ").replace("\r", " ")
        cleaned = cleaned.replace("&nbsp;", " ")
        cleaned = cleaned.replace("â", "")  # Example removal
        # Add other specific character removals if needed
        return " ".join(cleaned.split())  # Collapse multiple spaces
    except Exception as e:
        # Log only a snippet to avoid large text in logs
        logger.warning("Error cleaning tag text '%s': %s", tag_text[:50], e)
        return ""


###############################################################################
# Section: Label Checking Functions (Exact Match)
###############################################################################

# --- Part 1 Item Labels ---

def check_part1_item1_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 1, Item 1 (Financial Statements) label."""
    if not text:
        return False
    text_lower = text.lower()  # Lowercase once
    is_match = (
        ("item" in text_lower and "1" in text_lower) or
        ("financial" in text_lower and "statement" in text_lower)  # Allow singular
    )
    # Avoid matching Item 1A or 1B
    is_match = is_match and "1a" not in text_lower and "1b" not in text_lower
    if is_match and debug:
        logger.debug("Part 1 Item 1 (Exact) match found: %s", text)
    return is_match


def check_part1_item2_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 1, Item 2 (MD&A) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "2" in text_lower) or
        ("management" in text_lower and "discussion" in text_lower and "analysis" in text_lower) or
        ("management" in text_lower and "financial" in text_lower and "condition" in text_lower)
    )
    # Avoid matching Part 2 Item 2
    is_match = is_match and "unregistered" not in text_lower and "equity" not in text_lower
    if is_match and debug:
        logger.debug("Part 1 Item 2 (Exact) match found: %s", text)
    return is_match


def check_part1_item3_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 1, Item 3 (Market Risk Disclosures) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "3" in text_lower) or
        # Allow singular
        ("quantitative" in text_lower and "qualitative" in text_lower and "disclosure" in text_lower)
    )
    # Avoid matching Part 2 Item 3
    is_match = is_match and "defaults" not in text_lower and "senior" not in text_lower
    if is_match and debug:
        logger.debug("Part 1 Item 3 (Exact) match found: %s", text)
    return is_match


def check_part1_item4_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 1, Item 4 (Controls and Procedures) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "4" in text_lower) or
        ("controls" in text_lower and "procedures" in text_lower)
    )
    # Avoid matching Part 2 Item 4
    is_match = is_match and "mine" not in text_lower and "safety" not in text_lower
    if is_match and debug:
        logger.debug("Part 1 Item 4 (Exact) match found: %s", text)
    return is_match

# --- Part 2 Item Labels ---


def check_part2_item1_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 1 (Legal Proceedings) label."""
    if not text:
        return False
    text_lower = text.lower()
    # Check for Item 1 keywords but *exclude* if it also looks like Part 1 Item 1
    is_item1_keywords = (("item" in text_lower and "1" in text_lower) or
                         # Allow singular
                         ("legal" in text_lower and "proceeding" in text_lower))
    is_part1_item1 = check_part1_item1_label(
        text_lower, debug=False)  # Use the specific checker

    is_match = is_item1_keywords and not is_part1_item1
    # Additional check: If "part ii" or "part 2" is present, it's more likely Part 2 Item 1
    if not is_match and is_item1_keywords and ("part ii" in text_lower or "part 2" in text_lower):
        is_match = True

    # Avoid matching Item 1A/1B
    is_match = is_match and "1a" not in text_lower and "1b" not in text_lower

    if is_match and debug:
        logger.debug("Part 2 Item 1 (Exact) match found: %s", text)
    return is_match


def check_part2_item1a_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 1A (Risk Factors) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "1a" in text_lower) or
        ("risk" in text_lower and "factor" in text_lower)
    )
    # Try to exclude forward-looking statement disclaimers which often mention risk factors
    is_match = is_match and not (
        "forward-looking" in text_lower and "statement" in text_lower)
    if is_match and debug:
        logger.debug("Part 2 Item 1A (Exact) match found: %s", text)
    return is_match


def check_part2_item2_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 2 (Unregistered Sales...) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "2" in text_lower) or
        ("unregistered" in text_lower and "sales" in text_lower and "equity" in text_lower)
    )
    # Avoid matching Part 1 Item 2
    is_match = is_match and not (
        "management" in text_lower and "discussion" in text_lower)
    if is_match and debug:
        logger.debug("Part 2 Item 2 (Exact) match found: %s", text)
    return is_match


def check_part2_item3_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 3 (Defaults upon Senior Securities) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "3" in text_lower) or
        # "security" might vary
        ("defaults" in text_lower and "senior" in text_lower)
    )
    # Avoid matching Part 1 Item 3
    is_match = is_match and not (
        "quantitative" in text_lower and "qualitative" in text_lower)
    if is_match and debug:
        logger.debug("Part 2 Item 3 (Exact) match found: %s", text)
    return is_match


def check_part2_item4_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 4 (Mine Safety) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "4" in text_lower) or
        ("mine" in text_lower and "safety" in text_lower)  # Disclosure may vary
    )
    # Avoid matching Part 1 Item 4
    is_match = is_match and not (
        "controls" in text_lower and "procedures" in text_lower)
    if is_match and debug:
        logger.debug("Part 2 Item 4 (Exact) match found: %s", text)
    return is_match


def check_part2_item5_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 5 (Other Information) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "5" in text_lower) or
        ("other" in text_lower and "information" in text_lower)
    )
    if is_match and debug:
        logger.debug("Part 2 Item 5 (Exact) match found: %s", text)
    return is_match


def check_part2_item6_label(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 6 (Exhibits) label."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (
        ("item" in text_lower and "6" in text_lower) or
        ("exhibit" in text_lower)  # Allow singular
    )
    if is_match and debug:
        logger.debug("Part 2 Item 6 (Exact) match found: %s", text)
    return is_match


###############################################################################
# Section: Label Checking Functions (Fuzzy Match)
###############################################################################

def _log_fuzzy_match(item_name: str, text: str, target: str, ratio: int, threshold: int, debug: bool):
    """Logs detailed information about a fuzzy matching comparison if debug mode is enabled."""
    if debug:
        logger.debug("---- Fuzzy Match Check: %s ----", item_name)
        logger.debug("Input Text (snippet): '%s'", text[:200])
        logger.debug("Target Text: '%s'", target)
        logger.debug("Ratio: %d (Threshold: %d)", ratio, threshold)
        logger.debug("---- End Fuzzy Match Check ----")

# --- Part 1 Fuzzy Checks ---


def check_part1_item2_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 1, Item 2 (MD&A) label using fuzzy matching."""
    if not text:
        return False
    checks = [
        ("item 2", FUZZY_RATIO_P1_ITEM2),  # Basic check
        ("item 2. management's discussion and analysis",
         FUZZY_RATIO_P1_ITEM2_MGMT_DISC),
        ("management’s discussion and analysis of financial condition and results of operations",
         FUZZY_RATIO_P1_MGMT_DISC_FULL),
        ("management’s discussion and analysis", FUZZY_RATIO_P1_MGMT_DISC_SHORT),
    ]
    for target, threshold in checks:
        ratio = 0
        try:
            ratio = fuzz.ratio(text, target)
        except Exception as e:
            logger.error("Error during fuzz.ratio call for Part 1 Item 2. Type: %s, Msg: %s. Input (snippet): '%s', Target: '%s'", type(
                e).__name__, e, text[:200], target, exc_info=debug)
            continue
        _log_fuzzy_match("Part 1 Item 2", text, target,
                         ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False


def check_part1_item3_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 1, Item 3 (Market Risk) label using fuzzy matching."""
    if not text:
        return False
    checks = [
        ("item 3", FUZZY_RATIO_P1_ITEM3),
        ("quantitative and qualitative disclosures about market risk",
         FUZZY_RATIO_P1_ITEM3_QUANT_QUAL),
        ("quantitative and qualitative disclosures",
         FUZZY_RATIO_P1_ITEM3_QUANT_QUAL),  # Shorter version
    ]
    for target, threshold in checks:
        ratio = 0
        try:
            ratio = fuzz.ratio(text, target)
        except Exception as e:
            logger.error("Error during fuzz.ratio call for Part 1 Item 3. Type: %s, Msg: %s. Input (snippet): '%s', Target: '%s'", type(
                e).__name__, e, text[:200], target, exc_info=debug)
            continue
        _log_fuzzy_match("Part 1 Item 3", text, target,
                         ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False


def check_part1_item4_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 1, Item 4 (Controls) label using fuzzy matching."""
    if not text:
        return False
    checks = [
        ("item 4", FUZZY_RATIO_P1_ITEM4),
        ("controls and procedures", FUZZY_RATIO_P1_ITEM4_CONTROLS),
        ("item 4 controls and procedures", FUZZY_RATIO_P1_ITEM4_CONTROLS),
    ]
    for target, threshold in checks:
        ratio = 0
        try:
            ratio = fuzz.ratio(text, target)
        except Exception as e:
            logger.error("Error during fuzz.ratio call for Part 1 Item 4. Type: %s, Msg: %s. Input (snippet): '%s', Target: '%s'", type(
                e).__name__, e, text[:200], target, exc_info=debug)
            continue
        _log_fuzzy_match("Part 1 Item 4", text, target,
                         ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False

# --- Part 2 Fuzzy Checks ---


def check_part2_item1_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 1 (Legal) label using fuzzy matching."""
    if not text:
        return False
    # Exclude if it looks like Part 1 Item 1
    if check_part1_item1_label(text, debug=False):
        return False

    checks = [
        ("item 1", FUZZY_RATIO_P2_ITEM1),  # Basic check
        ("item 1. legal proceedings", FUZZY_RATIO_P2_ITEM1_LEGAL),
        ("legal proceedings", FUZZY_RATIO_P2_ITEM1_LEGAL),
    ]
    for target, threshold in checks:
        ratio = 0
        try:
            ratio = fuzz.ratio(text, target)
        except Exception as e:
            logger.error("Error during fuzz.ratio call for Part 2 Item 1. Type: %s, Msg: %s. Input (snippet): '%s', Target: '%s'", type(
                e).__name__, e, text[:200], target, exc_info=debug)
            continue
        _log_fuzzy_match("Part 2 Item 1", text, target,
                         ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False


def check_part2_item1a_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 1A (Risk Factors) label using fuzzy matching."""
    if not text:
        return False
    checks = [
        ("item 1a", FUZZY_RATIO_P2_ITEM1A),
        ("item 1a. risk factors", FUZZY_RATIO_P2_ITEM1A_RISK),
        ("item 1a.risk factors.", FUZZY_RATIO_P2_ITEM1A_RISK),  # Variation
        ("risk factors", FUZZY_RATIO_P2_RISK_FACTORS),
        ("riskfactors.", FUZZY_RATIO_P2_RISK_FACTORS),  # Variation
    ]
    for target, threshold in checks:
        ratio = 0
        try:
            ratio = fuzz.ratio(text, target)
        except Exception as e:
            logger.error("Error during fuzz.ratio call for Part 2 Item 1A. Type: %s, Msg: %s. Input (snippet): '%s', Target: '%s'", type(
                e).__name__, e, text[:200], target, exc_info=debug)
            continue
        _log_fuzzy_match("Part 2 Item 1A", text, target,
                         ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False


def check_part2_item2_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 2 (Unregistered Sales) label using fuzzy matching."""
    if not text:
        return False
    checks = [
        ("item 2", FUZZY_RATIO_P2_ITEM2),
        ("item 2. unregistered sales of equity securities and use of proceeds",
         FUZZY_RATIO_P2_ITEM2_UNREGISTERED),
        ("unregistered sales of equity securities",
         FUZZY_RATIO_P2_ITEM2_UNREGISTERED),
    ]
    for target, threshold in checks:
        ratio = 0
        try:
            ratio = fuzz.ratio(text, target)
        except Exception as e:
            logger.error("Error during fuzz.ratio call for Part 2 Item 2. Type: %s, Msg: %s. Input (snippet): '%s', Target: '%s'", type(
                e).__name__, e, text[:200], target, exc_info=debug)
            continue
        _log_fuzzy_match("Part 2 Item 2", text, target,
                         ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False


def check_part2_item3_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Checks if text likely represents a Part 2, Item 3 (Defaults) label using fuzzy matching."""
    if not text:
        return False
    checks = [
        ("item 3", FUZZY_RATIO_P2_ITEM3),
        ("item 3. defaults upon senior securities", FUZZY_RATIO_P2_ITEM3_DEFAULTS),
        ("defaults upon senior securities", FUZZY_RATIO_P2_ITEM3_DEFAULTS),
    ]
    for target, threshold in checks:
        ratio = 0
        try:
            ratio = fuzz.ratio(text, target)
        except Exception as e:
            logger.error("Error during fuzz.ratio call for Part 2 Item 3. Type: %s, Msg: %s. Input (snippet): '%s', Target: '%s'", type(
                e).__name__, e, text[:200], target, exc_info=debug)
            continue
        _log_fuzzy_match("Part 2 Item 3", text, target,
                         ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False

# Note: Fuzzy checks for Part 2 Items 4, 5, 6 were omitted as they are less commonly extracted
# but could be added following the same pattern if needed.


###############################################################################
# Section: Text Extraction Helpers
###############################################################################

def _extract_text_between_markers(main_text: str, start_marker: str, end_marker: str, is_fuzzy: bool = False, debug: bool = False) -> str:
    """
    Extracts textual content located between start and end marker strings.
    (Consolidated helper function similar to 10-K version)

    Args:
        main_text: The complete source text (e.g., raw HTML string) to search within.
        start_marker: The string defining the beginning of the target section.
        end_marker: The string defining the end of the target section.
        is_fuzzy: Controls the search method (True for simple substring search of tag strings,
                  False for quoted anchor name search).
        debug: If True, logs the found positions and details of the extraction.

    Returns:
        The extracted text segment between the markers (exclusive of the markers
        themselves), stripped of leading/trailing whitespace. Returns an empty
        string if markers are not found, found in the wrong order, or if any
        input is invalid.
    """
    if not main_text or not start_marker or not end_marker:
        logger.warning(
            "Extraction called with invalid input (main_text, start_marker, or end_marker is empty).")
        return ""

    start_pos = -1
    end_pos = -1
    start_pos_adjustment = 0

    try:
        if is_fuzzy:
            # Fuzzy mode: simple substring search for start and end markers (tag strings)
            start_pos = main_text.find(start_marker)
            end_pos = main_text.find(
                end_marker, start_pos + 1 if start_pos != -1 else 0)
            start_pos_adjustment = len(start_marker) if start_pos != -1 else 0
        else:
            # HREF mode: search for markers enclosed in quotes (anchor names/IDs)
            start_marker_quoted = f'"{start_marker}"'
            end_marker_quoted = f'"{end_marker}"'
            start_pos = main_text.find(start_marker_quoted)
            end_pos = main_text.find(
                end_marker_quoted, start_pos + 1 if start_pos != -1 else 0)
            start_pos_adjustment = len(
                start_marker_quoted) if start_pos != -1 else 0

    except Exception as e:
        logger.error("Error during marker search: %s", e, exc_info=debug)
        return ""

    if start_pos == -1 or end_pos == -1 or end_pos <= start_pos:
        if debug:
            logger.debug(
                "Markers not found or in wrong order. Start pos: %d, End pos: %d. Fuzzy: %s", start_pos, end_pos, is_fuzzy)
        return ""

    start_extraction = start_pos + start_pos_adjustment
    extracted_text = main_text[start_extraction:end_pos].strip()

    if debug:
        logger.debug("Text extraction details: Start Pos=%d, End Pos=%d, Adjusted Start=%d, Fuzzy=%s",
                     start_pos, end_pos, start_extraction, is_fuzzy)
        log_snippet = extracted_text[:150].replace(
            '\n', ' ') + ('...' if len(extracted_text) > 150 else '')
        logger.debug("Extracted Text Snippet: %s", log_snippet)

    return extracted_text

###############################################################################
# Section: Marker Finding Helper Functions
###############################################################################


def _find_item_markers_href(soup: BeautifulSoup, check_func_start: LabelCheckFunc, check_func_end_options: List[LabelCheckFunc], debug: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """
    Locates start and end marker IDs/names using hyperlink (`<a>`) tags (HREF method).
    (Consolidated helper function similar to 10-K version)

    Args:
        soup: The BeautifulSoup object representing the parsed HTML document.
        check_func_start: Function to identify the start item label text.
        check_func_end_options: List of functions to identify potential end item labels.
        debug: If True, enables detailed logging.

    Returns:
        A tuple containing the (start_marker_id, end_marker_id) extracted from hrefs,
        or (None, None) if markers are not found.
    """
    a_href_tags = soup.find_all('a', href=True)
    if not a_href_tags:
        if debug:
            logger.debug("No anchor tags with href found (HREF method).")
        return None, None

    start_marker_tag = None
    end_marker_tag = None
    start_marker_id = None
    end_marker_id = None
    start_marker_index = -1

    # Find Start Marker
    for i, tag in enumerate(a_href_tags):
        tag_text = _clean_tag_text(tag.text)
        if tag_text and check_func_start(tag_text, debug=False):
            start_marker_tag = tag
            start_marker_index = i
            if debug:
                logger.debug(
                    "Potential start marker tag (HREF) found at index %d: %s", i, tag)
            break

    if not start_marker_tag:
        if debug:
            logger.debug("Start marker tag (HREF) not identified.")
        return None, None

    # Find End Marker
    for tag in a_href_tags[start_marker_index + 1:]:
        tag_text = _clean_tag_text(tag.text)
        if tag_text:
            for check_func_end in check_func_end_options:
                if check_func_end(tag_text, debug=False):
                    end_marker_tag = tag
                    if debug:
                        logger.debug(
                            "Potential end marker tag (HREF) found: %s", tag)
                    break  # Use first valid end marker
            if end_marker_tag:
                break  # Exit outer loop

    if not end_marker_tag:
        if debug:
            logger.debug("End marker tag (HREF) not found after start marker.")
        return None, None

    # Extract IDs from HREFs
    try:
        start_href = start_marker_tag.attrs.get('href', '')
        end_href = end_marker_tag.attrs.get('href', '')
        if start_href.startswith('#') and len(start_href) > 1:
            start_marker_id = start_href[1:]
        if end_href.startswith('#') and len(end_href) > 1:
            end_marker_id = end_href[1:]
    except Exception as e:
        if debug:
            logger.warning("Error extracting href marker ID: %s",
                           e, exc_info=debug)
        return None, None

    if not start_marker_id or not end_marker_id:
        if debug:
            logger.debug("Invalid start or end marker ID extracted (HREF): start='%s', end='%s'",
                         start_marker_id, end_marker_id)
        return None, None

    if debug:
        logger.debug("Found HREF markers: Start ID='%s', End ID='%s'",
                     start_marker_id, end_marker_id)
    return start_marker_id, end_marker_id


def _find_item_markers_fuzzy(soup: BeautifulSoup, check_func_start: LabelCheckFunc, check_func_end_options: List[LabelCheckFunc], debug: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """
    Locates start and end marker *tags* using fuzzy matching on tag text content.
    (Consolidated helper function similar to 10-K version)

    Args:
        soup: The BeautifulSoup object representing the parsed HTML document.
        check_func_start: Fuzzy checking function for the start item label.
        check_func_end_options: List of fuzzy checking functions for potential end item labels.
        debug: If True, enables detailed logging.

    Returns:
        A tuple containing the string representation of the start and end marker tags,
        or (None, None) if suitable tags are not found.
    """
    all_tags = soup.find_all(True)
    if not all_tags:
        if debug:
            logger.debug("No tags found in document for fuzzy search.")
        return None, None

    start_marker_tag = None
    end_marker_tag = None
    start_marker_str = None
    end_marker_str = None
    start_marker_index = -1

    # Find Start Marker Tag
    for i, tag in enumerate(all_tags):
        if hasattr(tag, 'text') and tag.text:
            cleaned_text = _clean_tag_text(tag.text)
            if cleaned_text and check_func_start(cleaned_text, debug=False):
                start_marker_tag = tag
                start_marker_index = i
                if debug:
                    logger.debug("Potential start marker tag (Fuzzy) found at index %d: %s", i, str(
                        tag)[:100] + "...")
                break

    if not start_marker_tag:
        if debug:
            logger.debug("Start marker tag (Fuzzy) not identified.")
        return None, None

    # Find End Marker Tag
    for tag in all_tags[start_marker_index + 1:]:
        if hasattr(tag, 'text') and tag.text:
            cleaned_text = _clean_tag_text(tag.text)
            if cleaned_text:
                for check_func_end in check_func_end_options:
                    if check_func_end(cleaned_text, debug=False):
                        end_marker_tag = tag
                        if debug:
                            logger.debug(
                                "Potential end marker tag (Fuzzy) found: %s", str(tag)[:100] + "...")
                        break
                if end_marker_tag:
                    break

    if not end_marker_tag:
        if debug:
            logger.debug(
                "End marker tag (Fuzzy) not found after start marker.")
        return None, None

    # Return String Representations
    try:
        start_marker_str = str(start_marker_tag)
        end_marker_str = str(end_marker_tag)
    except Exception as e:
        if debug:
            logger.warning(
                "Error converting found tags to string: %s", e, exc_info=debug)
        return None, None

    if debug:
        logger.debug("Found Fuzzy markers: Start Tag='%s...', End Tag='%s...'",
                     start_marker_str[:100], end_marker_str[:100])
    return start_marker_str, end_marker_str


###############################################################################
# Section: Item-Specific Extraction Functions (using helpers)
###############################################################################

# --- Part 1 Item 2 (MD&A) ---

def extract_part1_item2_href(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Part 1, Item 2 (MD&A) text using the HREF marker method."""
    if debug:
        logger.debug(
            "Attempting Part 1 Item 2 extraction using HREF method...")
    # Item 2 ends at Item 3 or Item 4
    start_marker, end_marker = _find_item_markers_href(
        soup, check_part1_item2_label, [
            check_part1_item3_label, check_part1_item4_label], debug=debug
    )
    if start_marker and end_marker:
        extracted = _extract_text_between_markers(
            main_text, start_marker, end_marker, is_fuzzy=False, debug=debug)
        if extracted and debug:
            logger.debug("Successfully extracted Part 1 Item 2 via HREF.")
        return extracted
    if debug:
        logger.debug("HREF method failed for Part 1 Item 2.")
    return ""


def extract_part1_item2_fuzzy(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Part 1, Item 2 (MD&A) text using the fuzzy tag matching method."""
    if debug:
        logger.debug(
            "Attempting Part 1 Item 2 extraction using Fuzzy method...")
    start_marker, end_marker = _find_item_markers_fuzzy(
        soup, check_part1_item2_label_fuzzy, [
            check_part1_item3_label_fuzzy, check_part1_item4_label_fuzzy], debug=debug
    )
    if start_marker and end_marker:
        extracted = _extract_text_between_markers(
            main_text, start_marker, end_marker, is_fuzzy=True, debug=debug)
        if extracted and debug:
            logger.debug("Successfully extracted Part 1 Item 2 via Fuzzy.")
        return extracted
    if debug:
        logger.debug("Fuzzy method failed for Part 1 Item 2.")
    return ""

# --- Part 2 Item 1A (Risk Factors) ---


def extract_part2_item1a_href(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Part 2, Item 1A (Risk Factors) text using the HREF marker method."""
    if debug:
        logger.debug(
            "Attempting Part 2 Item 1A extraction using HREF method...")
    # Item 1A ends at Item 2, 3, 4, 5, or 6
    end_options = [
        check_part2_item2_label, check_part2_item3_label, check_part2_item4_label,
        check_part2_item5_label, check_part2_item6_label
    ]
    start_marker, end_marker = _find_item_markers_href(
        soup, check_part2_item1a_label, end_options, debug=debug
    )
    if start_marker and end_marker:
        extracted = _extract_text_between_markers(
            main_text, start_marker, end_marker, is_fuzzy=False, debug=debug)
        if extracted and debug:
            logger.debug("Successfully extracted Part 2 Item 1A via HREF.")
        return extracted
    if debug:
        logger.debug("HREF method failed for Part 2 Item 1A.")
    return ""


def extract_part2_item1a_fuzzy(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Part 2, Item 1A (Risk Factors) text using the fuzzy tag matching method."""
    if debug:
        logger.debug(
            "Attempting Part 2 Item 1A extraction using Fuzzy method...")
    end_options = [
        check_part2_item2_label_fuzzy, check_part2_item3_label_fuzzy
        # Add fuzzy checks for items 4, 5, 6 if needed and defined
    ]
    start_marker, end_marker = _find_item_markers_fuzzy(
        soup, check_part2_item1a_label_fuzzy, end_options, debug=debug
    )
    if start_marker and end_marker:
        extracted = _extract_text_between_markers(
            main_text, start_marker, end_marker, is_fuzzy=True, debug=debug)
        if extracted and debug:
            logger.debug("Successfully extracted Part 2 Item 1A via Fuzzy.")
        return extracted
    if debug:
        logger.debug("Fuzzy method failed for Part 2 Item 1A.")
    return ""


###############################################################################
# Section: Main Orchestration Function for 10-Q
###############################################################################

def extract_all_items_10q(soup: BeautifulSoup, html_content: str, filing_url: Optional[str] = None, debug: bool = False) -> Dict[str, Any]:
    """
    Orchestrates the extraction of specific items from a parsed 10-Q document.

    Currently extracts:
    - Part 1, Item 2 (MD&A)
    - Part 2, Item 1A (Risk Factors)

    Employs HREF method first, then falls back to Fuzzy method for each item.

    Args:
        soup: A BeautifulSoup object representing the fully parsed HTML document.
        html_content: The original, raw HTML source code as a string.
        filing_url: Optional source URL/path for logging context.
        debug: If True, enables detailed debug logging.

    Returns:
        A dictionary containing the extraction results:
        {
            "part1item2extract": str | None,
            "part1item2error": bool,
            "part2item1Aextract": str | None,
            "part2item1Aerror": bool
        }
    """
    if not isinstance(soup, BeautifulSoup) or not isinstance(html_content, str) or not html_content:
        logger.error("Invalid input to extract_all_items_10q.")
        return {
            "part1item2extract": None, "part1item2error": True,
            "part2item1Aextract": None, "part2item1Aerror": True,
        }

    results = {
        "part1item2extract": None, "part1item2error": False,
        "part2item1Aextract": None, "part2item1Aerror": False,
    }
    log_context = f"Context: {filing_url}" if filing_url else "Context: (Not provided)"

    # --- Part 1, Item 2 (MD&A) Extraction ---
    item_name = "Part 1 Item 2"
    try:
        p1i2_text = extract_part1_item2_href(soup, html_content, debug=debug)
        if not p1i2_text:
            if debug:
                logger.debug(
                    "HREF method failed for %s, trying Fuzzy method...", item_name)
            p1i2_text = extract_part1_item2_fuzzy(
                soup, html_content, debug=debug)
         
         
        # Apply cleaning steps progressively
        p1i2_text = remove_html_tables(
            p1i2_text)  # Removes <table> blocks
        # Extracts readable text from remaining HTML
        p1i2_text = get_readable_text_from_html(p1i2_text)
        # Clean up the text further
        p1i2_text = clean_extracted_text(p1i2_text)           
        

        results["part1item2extract"] = p1i2_text if p1i2_text else None
        if not results["part1item2extract"] and debug:
            logger.warning(
                "Failed to extract %s using both methods. %s", item_name, log_context)
    except Exception as e:
        results["part1item2error"] = True
        logger.error("Exception during %s extraction: %s. %s",
                     item_name, repr(e), log_context, exc_info=debug)

    # --- Part 2, Item 1A (Risk Factors) Extraction ---
    item_name = "Part 2 Item 1A"
    try:
        p2i1a_text = extract_part2_item1a_href(soup, html_content, debug=debug)
        if not p2i1a_text:
            if debug:
                logger.debug(
                    "HREF method failed for %s, trying Fuzzy method...", item_name)
            p2i1a_text = extract_part2_item1a_fuzzy(
                soup, html_content, debug=debug)
            
        # Apply cleaning steps progressively
        p2i1a_text = remove_html_tables(
            p2i1a_text)  # Removes <table> blocks
        # Extracts readable text from remaining HTML
        p2i1a_text = get_readable_text_from_html(p2i1a_text)
        # Clean up the text further
        p2i1a_text = clean_extracted_text(p2i1a_text)

        results["part2item1Aextract"] = p2i1a_text if p2i1a_text else None
        if not results["part2item1Aextract"] and debug:
            logger.warning(
                "Failed to extract %s using both methods. %s", item_name, log_context)
    except Exception as e:
        results["part2item1Aerror"] = True
        logger.error("Exception during %s extraction: %s. %s",
                     item_name, repr(e), log_context, exc_info=debug)

    return results
