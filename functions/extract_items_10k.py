# -*- coding: utf-8 -*-
"""
Provides functions to extract specific items (1, 1A, 7) from SEC 10-K filing documents.

Uses a prioritized approach:
1. Hyperlink anchors (HREF).
2. Fuzzy string matching on tag text.
3. Regex matching on minimally cleaned plain text (prepared only if needed, preserving line breaks).

Includes logic to handle variations in formatting and attempts to skip Table of Contents.
"""

import logging
import re
import os
from typing import Optional, Tuple, Dict, Any, List, Callable, Pattern

from bs4 import BeautifulSoup
# Ensure fuzzywuzzy is installed: pip install fuzzywuzzy[speedup]
from fuzzywuzzy import fuzz

from functions.metrics_items import remove_html_tables, get_readable_text_from_html

# Obtain a logger instance specific to this module.
logger = logging.getLogger(__name__)

# --- Constants for Fuzzy Matching Thresholds ---
# (Keep existing constants...)
FUZZY_RATIO_ITEM_1_BUSINESS = 92
FUZZY_RATIO_1_BUSINESS = 92
FUZZY_RATIO_ITEM_1 = 94
FUZZY_RATIO_ITEM_1_AND_2 = 95
FUZZY_RATIO_BUSINESS_PROPERTIES = 92
FUZZY_RATIO_ITEM_1_2_BUSINESS_PROPERTIES = 92
FUZZY_RATIO_BUSINESS = 90
FUZZY_RATIO_BUSINESS_COLON = 89
FUZZY_RATIO_ITEM_1_DESC_BUSINESS = 89
FUZZY_RATIO_ITEM_1_BUSINESS_DOT = 90
FUZZY_RATIO_ITEM_1A = 91
FUZZY_RATIO_ITEM_1A_NO_SPACE = 91
FUZZY_RATIO_ITEM_1A_RISK = 91
FUZZY_RATIO_ITEM_1A_RISK_DOT = 90
FUZZY_RATIO_RISK_FACTORS = 90
FUZZY_RATIO_RISKFACTORS_DOT = 90
FUZZY_RATIO_ITEM_1B = 92
FUZZY_RATIO_ITEM_1B_DOT = 90
FUZZY_RATIO_ITEM_1B_NO_SPACE = 92
FUZZY_RATIO_ITEM_1B_UNRESOLVED = 90
FUZZY_RATIO_UNRESOLVED = 90
FUZZY_RATIO_ITEM_2 = 92
FUZZY_RATIO_ITEM_2_NO_SPACE = 92
FUZZY_RATIO_ITEM_2_PROPERTIES_DOT = 90
FUZZY_RATIO_ITEM_2_DESC_PROPERTY = 92
FUZZY_RATIO_ITEM_2_DESC_PROPERTIES = 92
FUZZY_RATIO_ITEM_2_PROPERTIES = 92
FUZZY_RATIO_ITEM_2_PROPERTIES_COLON = 95
FUZZY_RATIO_PROPERTIES = 90
FUZZY_RATIO_ITEM_7 = 92
FUZZY_RATIO_ITEM_7_MGMT_DISC = 92
FUZZY_RATIO_MGMT_DISC_FULL = 90
FUZZY_RATIO_MGMT_DISC_SHORT = 90
FUZZY_RATIO_ITEM_7A = 91
FUZZY_RATIO_ITEM_7A_QUANT_QUAL = 91
FUZZY_RATIO_QUANT_QUAL_FULL = 90
FUZZY_RATIO_QUANT_QUAL_SHORT = 90
FUZZY_RATIO_ITEM_8 = 92
FUZZY_RATIO_ITEM_8_FIN_STMT = 90
FUZZY_RATIO_FIN_STMT_SUPP = 90

# --- Constants for Word Count Threshold ---
MIN_WORD_COUNT_THRESHOLD = 20

# --- Plain Text Regular Expression Patterns (for Fallback Method) ---

# Marker for start of main content (plain text version) - looks for "PART I" at start of a line
PART_I_TEXT_MARKER = re.compile(
    r"^[ \t]*PART\s+I\b", re.MULTILINE)  # Case sensitive

# Allow flexible spacing, handle entities if any survive minimal cleaning
ITEM_SPACING = r"(?:\s|&nbsp;|&#160;)+"

# Item 1 Start Pattern (Plain Text - Case Sensitive ITEM)
ITEM_1_TEXT_START_PATTERN = re.compile(
    # Look for ITEM 1 (case sensitive) potentially followed by . and BUSINESS (case insensitive) at start of line
    r"^[ \t]*ITEM" + ITEM_SPACING +
    r"1\b\.?(?!\s*[AaBb](?:\.|\b))(?:" + ITEM_SPACING + r"BUSINESS\b)?"
    # Also allow BUSINESS alone (case insensitive) at start of line
    + r"|^[ \t]*BUSINESS\b",
    re.IGNORECASE | re.MULTILINE
)

# Item 1A Start Pattern (Plain Text - Case Sensitive ITEM)
ITEM_1A_TEXT_START_PATTERN = re.compile(
    # Look for ITEM 1A (case sensitive) potentially followed by . and RISK FACTORS (case insensitive) at start of line
    r"^[ \t]*ITEM" + ITEM_SPACING +
    r"1\s*A\b\.?(?:" + ITEM_SPACING + r"RISK\s+FACTORS?\b)?"
    # Also allow RISK FACTORS alone (case insensitive) at start of line
    + r"|^[ \t]*RISK\s+FACTORS?\b",
    re.IGNORECASE | re.MULTILINE
)

# Item 7 Start Pattern (Plain Text - Case Sensitive ITEM)
ITEM_7_TEXT_START_PATTERN = re.compile(
    # Look for ITEM 7 (case sensitive) potentially followed by . and MD&A phrase part (case insensitive) at start of line
    r"^[ \t]*ITEM" + ITEM_SPACING +
    r"7\b\.?(?!\s*A(?:\.|\b))(?:" + ITEM_SPACING +
    r"MANAGEMENT['’]?S\s+DISCUSSION\b)?"
    # Full MD&A phrase (case insensitive) at start of line
    + r"|^[ \t]*MANAGEMENT['’]?S\s+DISCUSSION\s+AND\s+ANALYSIS\b",
    re.IGNORECASE | re.MULTILINE
)

# Item 1 End Pattern - Looks for Item 1A, 1B, 1C, or 2 heading
ITEM_1_TEXT_END_PATTERN = re.compile(
    r"^[ \t]*ITEM" + ITEM_SPACING + 
    r"(1\s*[ABC]|2)\b\.?",
    re.MULTILINE  # Case sensitive ITEM
)

# Item 1A End Pattern - Looks for Item 1B, 1C, or 2 heading
ITEM_1A_TEXT_END_PATTERN = re.compile(
    r"^[ \t]*ITEM" + ITEM_SPACING + 
    r"(1\s*[BC]|2)\b\.?",
    re.MULTILINE  # Case sensitive ITEM
)

# Item 7 End Pattern - Looks for Item 7A or 8 heading
ITEM_7_TEXT_END_PATTERN = re.compile(
    r"^[ \t]*ITEM" + ITEM_SPACING + 
    r"(7\s*A|8)\b\.?",
    re.MULTILINE  # Case sensitive ITEM
)

#####################################
# Section: Label Checking Functions (Exact/Fuzzy for HREF/Fuzzy Methods)
#####################################
# (No changes from previous version)
LabelCheckFunc = Callable[[Optional[str], bool], bool]  # Type alias
# ... (Keep all check_item_X_label and check_item_X_label_fuzzy functions) ...


def check_item_1_label(text: Optional[str], debug: bool = False) -> bool:
    """Exact check for Item 1 labels."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (("item" in text_lower and "1" in text_lower)
                or ("business" in text_lower))
    is_match = is_match and "1a" not in text_lower and "1b" not in text_lower
    if is_match and debug:
        logger.debug("Item 1 (Exact) match found: %s", text)
    return is_match


def check_item_1a_label(text: Optional[str], debug: bool = False) -> bool:
    """Exact check for Item 1A labels."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (("item" in text_lower and "1a" in text_lower)
                or ("risk" in text_lower and "factor" in text_lower))
    if is_match and debug:
        logger.debug("Item 1A (Exact) match found: %s", text)
    return is_match


def check_item_1b_label(text: Optional[str], debug: bool = False) -> bool:
    """Exact check for Item 1B labels."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (("item" in text_lower and "1b" in text_lower) or (
        "unresolved" in text_lower and "staff" in text_lower and "comment" in text_lower))
    if is_match and debug:
        logger.debug("Item 1B (Exact) match found: %s", text)
    return is_match


def check_item_2_label(text: Optional[str], debug: bool = False) -> bool:
    """Exact check for Item 2 labels."""
    if not text:
        return False
    text_lower = text.lower()
    # Avoid Item 12
    is_item_2 = (
        "item" in text_lower and "2" in text_lower and "1" not in text_lower)
    is_properties_only = (
        "properties" in text_lower and "business" not in text_lower)
    is_match = is_item_2 or is_properties_only
    if is_match and debug:
        logger.debug("Item 2 (Exact) match found: %s", text)
    return is_match


def check_item_7_label(text: Optional[str], debug: bool = False) -> bool:
    """Exact check for Item 7 labels."""
    if not text:
        return False
    text_lower = text.lower()
    is_item_7 = (
        "item" in text_lower and "7" in text_lower and "7a" not in text_lower)
    is_mda = (
        "management" in text_lower and "discussion" in text_lower and "analysis" in text_lower)
    is_match = is_item_7 or is_mda
    if is_match and debug:
        logger.debug("Item 7 (Exact) match found: %s", text)
    return is_match


def check_item_7a_label(text: Optional[str], debug: bool = False) -> bool:
    """Exact check for Item 7A labels."""
    if not text:
        return False
    text_lower = text.lower()
    is_match = (("item" in text_lower and "7a" in text_lower) or (
        "quantitative" in text_lower and "qualitative" in text_lower and "disclosure" in text_lower))
    if is_match and debug:
        logger.debug("Item 7A (Exact) match found: %s", text)
    return is_match


def check_item_8_label(text: Optional[str], debug: bool = False) -> bool:
    """Exact check for Item 8 labels."""
    if not text:
        return False
    text_lower = text.lower()
    if "15" in text_lower:
        return False  # Avoid Item 15
    is_match = (("item" in text_lower and "8" in text_lower) or (
        "financial" in text_lower and "statement" in text_lower))
    if is_match and debug:
        logger.debug("Item 8 (Exact) match found: %s", text)
    return is_match


def _log_fuzzy_match(item_name: str, text: str, target: str, fuzzy_match_ratio: int, threshold: int, debug: bool):
    """Logs detailed information about a fuzzy matching comparison if debug mode is enabled."""
    if debug:
        logger.debug("---- Fuzzy Match Check: %s ----", item_name)
        logger.debug("Input Text: '%s'", text)
        logger.debug("Target Text: '%s'", target)
        logger.debug("Ratio: %d (Threshold: %d)", fuzzy_match_ratio, threshold)
        logger.debug("---- End Fuzzy Match Check ----")


def check_item_1_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Fuzzy check for Item 1 labels."""
    if not text:
        return False
    checks = [("item 1. business", FUZZY_RATIO_ITEM_1_BUSINESS), ("1. business", FUZZY_RATIO_1_BUSINESS), ("item 1", FUZZY_RATIO_ITEM_1), ("item 1 and 2", FUZZY_RATIO_ITEM_1_AND_2), ("business and properties", FUZZY_RATIO_BUSINESS_PROPERTIES), ("item 1 and 2. business and properties",
                                                                                                                                                                                                                                                     FUZZY_RATIO_ITEM_1_2_BUSINESS_PROPERTIES), ("business", FUZZY_RATIO_BUSINESS), ("business:", FUZZY_RATIO_BUSINESS_COLON), ("item 1 – description of business.", FUZZY_RATIO_ITEM_1_DESC_BUSINESS), ("item 1.business.", FUZZY_RATIO_ITEM_1_BUSINESS_DOT),]
    for target, threshold in checks:
        ratio_score = fuzz.ratio(text, target)
        _log_fuzzy_match("Item 1", text, target, ratio_score, threshold, debug)
        if ratio_score >= threshold:
            return True
    return False


def check_item_1a_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Fuzzy check for Item 1A labels."""
    if not text:
        return False
    checks = [("item 1a", FUZZY_RATIO_ITEM_1A), ("item1a", FUZZY_RATIO_ITEM_1A_NO_SPACE), ("item 1a. risk factors", FUZZY_RATIO_ITEM_1A_RISK),
              ("item 1a.risk factors.", FUZZY_RATIO_ITEM_1A_RISK_DOT), ("risk factors", FUZZY_RATIO_RISK_FACTORS), ("riskfactors.", FUZZY_RATIO_RISKFACTORS_DOT),]
    for target, threshold in checks:
        ratio_score = fuzz.ratio(text, target)
        _log_fuzzy_match("Item 1A", text, target,
                         ratio_score, threshold, debug)
        if ratio_score >= threshold:
            return True
    return False


def check_item_1b_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Fuzzy check for Item 1B labels."""
    if not text:
        return False
    checks = [("item 1b", FUZZY_RATIO_ITEM_1B), ("item 1b.", FUZZY_RATIO_ITEM_1B_DOT), ("item1b", FUZZY_RATIO_ITEM_1B_NO_SPACE),
              ("item 1b. unresolved staff comments", FUZZY_RATIO_ITEM_1B_UNRESOLVED), ("unresolved staff comments", FUZZY_RATIO_UNRESOLVED),]
    for target, threshold in checks:
        ratio_score = fuzz.ratio(text, target)
        _log_fuzzy_match("Item 1B", text, target,
                         ratio_score, threshold, debug)
        if ratio_score >= threshold:
            return True
    return False


def check_item_2_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Fuzzy check for Item 2 labels."""
    if not text:
        return False
    if "12" in text:
        return False  # Avoid Item 12
    checks = [("item 2", FUZZY_RATIO_ITEM_2), ("item2", FUZZY_RATIO_ITEM_2_NO_SPACE), ("item 2. properties.", FUZZY_RATIO_ITEM_2_PROPERTIES_DOT), ("item 2. description of property", FUZZY_RATIO_ITEM_2_DESC_PROPERTY),
              ("item 2 - description of properties", FUZZY_RATIO_ITEM_2_DESC_PROPERTIES), ("item 2. properties", FUZZY_RATIO_ITEM_2_PROPERTIES), ("item2: properties", FUZZY_RATIO_ITEM_2_PROPERTIES_COLON), ("properties", FUZZY_RATIO_PROPERTIES),]
    for target, threshold in checks:
        ratio_score = fuzz.ratio(text, target)
        _log_fuzzy_match("Item 2", text, target, ratio_score, threshold, debug)
        if ratio_score >= threshold:
            return True
    return False


def check_item_7_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Fuzzy check for Item 7 labels."""
    if not text:
        return False
    checks = [("item 7", FUZZY_RATIO_ITEM_7), ("item 7. management's discussion and analysis of financial", FUZZY_RATIO_ITEM_7_MGMT_DISC),
              ("management’s discussion and analysis of financial condition and results of operations", FUZZY_RATIO_MGMT_DISC_FULL), ("management’s discussion and analysis", FUZZY_RATIO_MGMT_DISC_SHORT),]
    for target, threshold in checks:
        ratio = fuzz.ratio(text, target)
        _log_fuzzy_match("Item 7", text, target, ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False


def check_item_7a_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Fuzzy check for Item 7A labels."""
    if not text:
        return False
    checks = [("item 7a", FUZZY_RATIO_ITEM_7A), ("item 7a quantitative and qualitative disclosures about market risk", FUZZY_RATIO_ITEM_7A_QUANT_QUAL),
              ("quantitative and qualitative disclosures about market risk", FUZZY_RATIO_QUANT_QUAL_FULL), ("quantitative and qualitative disclosures", FUZZY_RATIO_QUANT_QUAL_SHORT),]
    for target, threshold in checks:
        ratio = fuzz.ratio(text, target)
        _log_fuzzy_match("Item 7A", text, target, ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False


def check_item_8_label_fuzzy(text: Optional[str], debug: bool = False) -> bool:
    """Fuzzy check for Item 8 labels."""
    if not text:
        return False
    if "15" in text:
        return False  # Avoid Item 15
    checks = [("item 8", FUZZY_RATIO_ITEM_8), ("item 8. financial statements and supplementary data", FUZZY_RATIO_ITEM_8_FIN_STMT),
              ("financial statements and supplemental data", FUZZY_RATIO_FIN_STMT_SUPP), ("item 8 financial statements and supplemental data", FUZZY_RATIO_FIN_STMT_SUPP),]
    for target, threshold in checks:
        ratio = fuzz.ratio(text, target)
        _log_fuzzy_match("Item 8", text, target, ratio, threshold, debug)
        if ratio >= threshold:
            return True
    return False

#####################################
# Section: Text Extraction Helpers
#####################################


def _clean_tag_text(tag_text: Optional[str]) -> str:
    """Cleans text extracted from HTML tags for fuzzy matching (lowercase, normalize space)."""
    if not tag_text:
        return ""
    try:
        cleaned = tag_text.lower().replace("\n", " ").replace("\r", " ").replace(
            "&nbsp;", " ").replace("&#160;", " ").replace("â", "")
        return " ".join(cleaned.split())
    except Exception as e:
        logger.warning("Error cleaning tag text '%s': %s", tag_text[:50], e)
        return ""


def _minimal_clean_for_regex(text: str) -> str:
    """Minimally cleans text for regex matching, preserving case and line breaks."""
    if not text:
        return ""
    try:
        # Replace HTML entities for spaces first
        cleaned = text.replace("&nbsp;", " ").replace("&#160;", " ")
        # Normalize horizontal whitespace (spaces, tabs) to single space
        cleaned = re.sub(r'[ \t]+', ' ', cleaned)
        # Normalize multiple line breaks to a maximum of two to represent paragraphs
        cleaned = re.sub(r'\n\s*\n+', '\n\n', cleaned)
        # Strip leading/trailing whitespace from each line but keep overall structure
        cleaned_lines = [line.strip() for line in cleaned.splitlines()]
        # Join back and strip overall start/end whitespace
        return "\n".join(cleaned_lines).strip()
    except Exception as e:
        logger.warning("Error during minimal cleaning for regex: %s", e)
        return text  # Return original on error


def extract_text_between_markers(main_text: str, start_marker: str, end_marker: str, is_fuzzy: bool = False, debug: bool = False) -> str:
    """Extracts HTML content located between start and end marker strings."""
    if not main_text or not start_marker or not end_marker:
        return ""
    start_pos, end_pos, start_pos_adjustment = -1, -1, 0
    try:
        if is_fuzzy:  # Simple substring search for tag strings
            start_pos = main_text.find(start_marker)
            # Search after start marker
            end_pos = main_text.find(
                end_marker, start_pos + len(start_marker) if start_pos != -1 else 0)
            start_pos_adjustment = len(start_marker) if start_pos != -1 else 0
        else:  # HREF mode: search for markers enclosed in quotes
            start_marker_quoted = f'"{start_marker}"'
            end_marker_quoted = f'"{end_marker}"'
            start_pos = main_text.find(start_marker_quoted)
            end_pos = main_text.find(end_marker_quoted, start_pos + len(
                start_marker_quoted) if start_pos != -1 else 0)  # Search after start marker
            start_pos_adjustment = len(
                start_marker_quoted) if start_pos != -1 else 0
    except Exception as e:
        logger.error("Error during HTML marker search: %s", e, exc_info=debug)
        return ""
    if start_pos == -1 or end_pos == -1 or end_pos <= start_pos:
        if debug:
            logger.debug(
                "HTML Markers not found/wrong order. Start: %d, End: %d, Fuzzy: %s", start_pos, end_pos, is_fuzzy)
        return ""
    start_extraction = start_pos + start_pos_adjustment
    extracted_html = main_text[start_extraction:end_pos].strip()
    # if debug: # Commented out for less verbosity
    #     logger.debug("HTML Extraction Details: StartPos=%d, EndPos=%d, AdjustedStart=%d, Fuzzy=%s", start_pos, end_pos, start_extraction, is_fuzzy)
    # log_snippet = extracted_html[:150].replace('\n', ' ') + ('...' if len(extracted_html) > 150 else '')
    # logger.debug("Extracted HTML Snippet: %s", log_snippet)
    return extracted_html  # Return the raw HTML snippet

#####################################
# Section: Extraction Logic (HREF-based)
#####################################
# (No changes needed here)


def _find_item_markers_href(soup: BeautifulSoup, check_func_start: LabelCheckFunc, check_func_end_options: List[LabelCheckFunc], debug: bool = False) -> Tuple[Optional[str], Optional[str]]:
    # ... (implementation remains the same) ...
    a_href_tags = soup.find_all('a', href=True)
    if not a_href_tags:
        if debug:
            logger.debug("No anchor tags with href found (HREF method).")
        return None, None
    start_marker_tag, end_marker_tag = None, None
    start_marker_id, end_marker_id = None, None
    start_marker_index = -1
    for i, tag in enumerate(a_href_tags):
        tag_text = _clean_tag_text(tag.text)
        if tag_text and check_func_start(tag_text, debug=False):
            start_marker_tag = tag
            start_marker_index = i
            if debug:
                logger.debug(
                    "Potential start marker tag (HREF) index %d: %s", i, tag)
            break
    if not start_marker_tag:
        if debug:
            logger.debug("Start marker tag (HREF) not identified.")
        return None, None
    for tag in a_href_tags[start_marker_index + 1:]:
        tag_text = _clean_tag_text(tag.text)
        if tag_text:
            for check_func_end in check_func_end_options:
                if check_func_end(tag_text, debug=False):
                    end_marker_tag = tag
                    if debug:
                        logger.debug(
                            "Potential end marker tag (HREF) found: %s", tag)
                    break
        if end_marker_tag:
            break
    if not end_marker_tag:
        if debug:
            logger.debug("End marker tag (HREF) not found after start marker.")
        return None, None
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
            logger.debug("Invalid start/end marker ID (HREF): start='%s', end='%s'",
                         start_marker_id, end_marker_id)
        return None, None
    if debug:
        logger.debug("Found HREF markers: Start ID='%s', End ID='%s'",
                     start_marker_id, end_marker_id)
    return start_marker_id, end_marker_id


def extract_item_1_href(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Item 1 HTML snippet using the HREF marker method."""
    # ... (implementation remains the same) ...
    if debug:
        logger.debug("Attempting Item 1 extraction (HREF)...")
    start_marker, end_marker = _find_item_markers_href(soup, check_item_1_label, [
                                                       check_item_1a_label, check_item_1b_label, check_item_2_label], debug=debug)
    if start_marker and end_marker:
        return extract_text_between_markers(main_text, start_marker, end_marker, is_fuzzy=False, debug=debug)
    if debug:
        logger.debug("Failed: Item 1 (HREF).")
    return ""


def extract_item_1a_href(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Item 1A HTML snippet using the HREF marker method."""
    # ... (implementation remains the same) ...
    if debug:
        logger.debug("Attempting Item 1A extraction (HREF)...")
    start_marker, end_marker = _find_item_markers_href(soup, check_item_1a_label, [
                                                       check_item_1b_label, check_item_2_label], debug=debug)
    if start_marker and end_marker:
        return extract_text_between_markers(main_text, start_marker, end_marker, is_fuzzy=False, debug=debug)
    if debug:
        logger.debug("Failed: Item 1A (HREF).")
    return ""


def extract_item_7_href(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Item 7 HTML snippet using the HREF marker method."""
    # ... (implementation remains the same) ...
    if debug:
        logger.debug("Attempting Item 7 extraction (HREF)...")
    start_marker, end_marker = _find_item_markers_href(
        soup, check_item_7_label, [check_item_7a_label, check_item_8_label], debug=debug)
    if start_marker and end_marker:
        return extract_text_between_markers(main_text, start_marker, end_marker, is_fuzzy=False, debug=debug)
    if debug:
        logger.debug("Failed: Item 7 (HREF).")
    return ""

#####################################
# Section: Extraction Logic (Fuzzy Match on Tags)
#####################################
# (No changes needed here)


def _find_item_markers_fuzzy(soup: BeautifulSoup, check_func_start: LabelCheckFunc, check_func_end_options: List[LabelCheckFunc], debug: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """Locates start and end marker *tags* using fuzzy matching on their text content."""
    # ... (implementation remains the same) ...
    all_tags = soup.find_all(True)
    if not all_tags:
        if debug:
            logger.debug("No tags found for fuzzy search.")
        return None, None
    start_marker_tag, end_marker_tag = None, None
    start_marker_str, end_marker_str = None, None
    start_marker_index = -1
    for i, tag in enumerate(all_tags):
        if hasattr(tag, 'text') and tag.text:
            cleaned_text = _clean_tag_text(tag.text)
            # Use fuzzy check here
            if cleaned_text and check_func_start(cleaned_text, debug=debug):
                start_marker_tag = tag
                start_marker_index = i
                if debug:
                    logger.debug(
                        "Potential start marker tag (Fuzzy) index %d: %s", i, str(tag)[:100]+"...")
                break
    if not start_marker_tag:
        if debug:
            logger.debug("Start marker tag (Fuzzy) not identified.")
        return None, None
    for tag in all_tags[start_marker_index + 1:]:
        if hasattr(tag, 'text') and tag.text:
            cleaned_text = _clean_tag_text(tag.text)
            if cleaned_text:
                for check_func_end in check_func_end_options:
                    if check_func_end(cleaned_text, debug=debug):  # Use fuzzy check here
                        end_marker_tag = tag
                        if debug:
                            logger.debug(
                                "Potential end marker tag (Fuzzy) found: %s", str(tag)[:100]+"...")
                        break
        if end_marker_tag:
            break
    if not end_marker_tag:
        if debug:
            logger.debug(
                "End marker tag (Fuzzy) not found after start marker.")
        return None, None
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


def extract_item_1_fuzzy(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Item 1 HTML snippet using the fuzzy tag matching method."""
    if debug:
        logger.debug("Attempting Item 1 extraction (Fuzzy)...")
    start_marker, end_marker = _find_item_markers_fuzzy(soup, check_item_1_label_fuzzy, [
                                                        check_item_1a_label_fuzzy, check_item_1b_label_fuzzy, check_item_2_label_fuzzy], debug=debug)
    if start_marker and end_marker:
        extracted = extract_text_between_markers(
            main_text, start_marker, end_marker, is_fuzzy=True, debug=debug)
        if extracted and debug:
            logger.debug("Success (preliminary): Item 1 (Fuzzy).")
        return extracted
    if debug:
        logger.debug("Failed: Item 1 (Fuzzy).")
    return ""


def extract_item_1a_fuzzy(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Item 1A HTML snippet using the fuzzy tag matching method."""
    if debug:
        logger.debug("Attempting Item 1A extraction (Fuzzy)...")
    start_marker, end_marker = _find_item_markers_fuzzy(soup, check_item_1a_label_fuzzy, [
                                                        check_item_1b_label_fuzzy, check_item_2_label_fuzzy], debug=debug)
    if start_marker and end_marker:
        extracted = extract_text_between_markers(
            main_text, start_marker, end_marker, is_fuzzy=True, debug=debug)
        if extracted and debug:
            logger.debug("Success (preliminary): Item 1A (Fuzzy).")
        return extracted
    if debug:
        logger.debug("Failed: Item 1A (Fuzzy).")
    return ""


def extract_item_7_fuzzy(soup: BeautifulSoup, main_text: str, debug: bool = False) -> str:
    """Extracts Item 7 HTML snippet using the fuzzy tag matching method."""
    if debug:
        logger.debug("Attempting Item 7 extraction (Fuzzy)...")
    start_marker, end_marker = _find_item_markers_fuzzy(soup, check_item_7_label_fuzzy, [
                                                        check_item_7a_label_fuzzy, check_item_8_label_fuzzy], debug=debug)
    if start_marker and end_marker:
        extracted = extract_text_between_markers(
            main_text, start_marker, end_marker, is_fuzzy=True, debug=debug)
        if extracted and debug:
            logger.debug("Success (preliminary): Item 7 (Fuzzy).")
        return extracted
    if debug:
        logger.debug("Failed: Item 7 (Fuzzy).")
    return ""


#####################################
# Section: Extraction Logic (Plain Text Regex Fallback) - REVISED
#####################################
def _extract_item_plain_text_regex(
    item_name: str,
    minimally_cleaned_text: str,  # Expects text cleaned by _minimal_clean_for_regex
    start_pattern: Pattern,
    end_pattern: Pattern,       # Now uses specific end pattern for each item
    content_start_offset: int = 0,
    debug: bool = False
) -> Optional[str]:
    """
    Extracts item text using regex patterns on minimally cleaned plain text.
    Searches *after* the content_start_offset. Uses section-specific end patterns.
    Falls back to generic NEXT_ITEM_OR_PART_PATTERN if specific end pattern not found.
    """
    if not minimally_cleaned_text:
        return None
    extracted_text: Optional[str] = None
    try:
        # 1. Search for the specific item's start marker *after* the content start offset
        start_match = start_pattern.search(
            minimally_cleaned_text, pos=content_start_offset)
        if not start_match:
            if debug:
                logger.debug(
                    "Plain Text Regex: Start marker not found for %s (after offset %d).", item_name, content_start_offset)
            return None

        start_pos = start_match.end()
        if debug:
            logger.debug("Plain Text Regex: Found potential start for %s at index %d (raw text: '%s').",
                         item_name, start_match.start(), start_match.group(0).strip())

        # 2. Search for the specific end pattern *after* the found start position
        end_match = end_pattern.search(minimally_cleaned_text, pos=start_pos)
        
        # If specific end pattern not found, fall back to generic pattern
        if not end_match:
            if debug:
                logger.debug(
                    "Plain Text Regex: Specific end pattern not found for %s. Trying generic end pattern...", item_name)
                
            # Define a generic pattern right here to avoid dependency issues
            generic_end_pattern = re.compile(
                r"^[ \t]*ITEM" + ITEM_SPACING +
                r"\d{1,2}[a-z]?\b\.?"  # Next ITEM X. heading
                + r"|^[ \t]*PART\s+(?:II|III|IV)\b",  # Next PART Y heading
                re.MULTILINE  # Case sensitive ITEM/PART
            )
            
            end_match = generic_end_pattern.search(minimally_cleaned_text, pos=start_pos)
        
        if not end_match:
            if debug:
                logger.warning(
                    "Plain Text Regex: No end marker found for %s (searched from pos %d). Extracting till end.", 
                    item_name, start_pos)
            end_pos = len(minimally_cleaned_text)  # Fallback: extract to end
        else:
            end_pos = end_match.start()  # End before the start of the next item/part
            if debug:
                logger.debug("Plain Text Regex: Found end marker for %s at index %d (raw text: '%s').",
                             item_name, end_match.start(), end_match.group(0).strip())

        if end_pos <= start_pos:
            if debug:
                logger.warning(
                    "Plain Text Regex: End marker found before or at start marker for %s. No text extracted.", item_name)
            return None

        # Extract the plain text slice
        extracted_text = minimally_cleaned_text[start_pos:end_pos].strip()

        # Check word count AFTER extraction
        final_word_count = len(extracted_text.split())
        if final_word_count < MIN_WORD_COUNT_THRESHOLD:
            if debug:
                logger.warning("Plain Text Regex: Extracted text for %s has insufficient words (%d < %d). Discarding.",
                               item_name, final_word_count, MIN_WORD_COUNT_THRESHOLD)
            return None  # Discard short results

        if debug:
            logger.info("Success: %s extracted using Plain Text Regex. Word count: %d.",
                        item_name, final_word_count)

    except Exception as e:
        logger.error("Error during Plain Text Regex extraction for %s: %s",
                     item_name, e, exc_info=debug)
        return None

    # Return the minimally cleaned text directly (if word count sufficient)
    return extracted_text if extracted_text else None


def extract_item_1_plain_text_regex(minimally_cleaned_text: str, start_offset: int, debug: bool = False) -> Optional[str]:
    """Wrapper to extract Item 1 using Plain Text Regex with specific end pattern."""
    if debug:
        logger.debug("Attempting Item 1 extraction (Plain Text Regex)...")
    return _extract_item_plain_text_regex("Item 1", minimally_cleaned_text, 
                                         ITEM_1_TEXT_START_PATTERN, 
                                         ITEM_1_TEXT_END_PATTERN, 
                                         start_offset, debug)


def extract_item_1a_plain_text_regex(minimally_cleaned_text: str, start_offset: int, debug: bool = False) -> Optional[str]:
    """Wrapper to extract Item 1A using Plain Text Regex with specific end pattern."""
    if debug:
        logger.debug("Attempting Item 1A extraction (Plain Text Regex)...")
    return _extract_item_plain_text_regex("Item 1A", minimally_cleaned_text, 
                                         ITEM_1A_TEXT_START_PATTERN, 
                                         ITEM_1A_TEXT_END_PATTERN, 
                                         start_offset, debug)


def extract_item_7_plain_text_regex(minimally_cleaned_text: str, start_offset: int, debug: bool = False) -> Optional[str]:
    """Wrapper to extract Item 7 using Plain Text Regex with specific end pattern."""
    if debug:
        logger.debug("Attempting Item 7 extraction (Plain Text Regex)...")
    return _extract_item_plain_text_regex("Item 7", minimally_cleaned_text, 
                                         ITEM_7_TEXT_START_PATTERN, 
                                         ITEM_7_TEXT_END_PATTERN, 
                                         start_offset, debug)
    
#####################################
# Section: Main Orchestration Function - COMBINED/OPTIMIZED APPROACH REVISED
#####################################

def extract_all_items_10k(soup: BeautifulSoup, html_content: str, file_path: Optional[str] = None, debug: bool = False) -> Dict[str, Any]:
    """
    Orchestrates the extraction of Items 1, 1A, and 7 from a 10-K document.
    Uses HREF > Fuzzy > Plain Text Regex priority. Defers full text processing.
    Applies appropriate cleaning based on the successful method.
    """
    # --- Input Validation ---
    if not isinstance(soup, BeautifulSoup) or not isinstance(html_content, str) or not html_content:
        logger.error("Invalid input to extract_all_items_10k.")
        return {"item1_text": None, "item1_error": True, "item1a_text": None, "item1a_error": True, "item7_text": None, "item7_error": True}

    results = {"item1_text": None, "item1_error": False, "item1a_text": None,
               "item1a_error": False, "item7_text": None, "item7_error": False}
    log_context = f"Context: {os.path.basename(file_path)}" if file_path else "Context: (Not provided)"
    if debug:    
        logger.info(
        "Starting item extraction (HREF > Fuzzy > Plain Text Regex) for %s", log_context)

    # --- Placeholders for deferred text processing ---
    minimally_cleaned_full_text: Optional[str] = None
    content_start_offset_plain = 0
    full_text_prepared = False  # Flag to avoid reprocessing

    # --- Helper Function for Prioritized Extraction Attempts ---
    def attempt_extraction(item_name: str, href_func, fuzzy_func, regex_plain_text_func) -> Optional[str]:
        """Attempts extraction using HREF, Fuzzy, then Plain Text Regex methods."""
        nonlocal minimally_cleaned_full_text, content_start_offset_plain, full_text_prepared

        raw_extracted_html: Optional[str] = None
        final_plain_text: Optional[str] = None
        method_used = "None"
        error_occurred = False

        try:
            # --- Attempt 1: HREF ---
            if debug:
                logger.debug("Attempting %s extraction (HREF)... %s",
                             item_name, log_context)
            raw_extracted_html = href_func(soup, html_content, debug=debug)
            # Basic check if not empty/tiny
            if raw_extracted_html and len(raw_extracted_html) > 50:
                method_used = "HREF"
            else:
                raw_extracted_html = None

            # --- Attempt 2: Fuzzy (if HREF failed) ---
            if not raw_extracted_html:
                if debug:
                    logger.debug(
                        "HREF failed for %s. Trying Fuzzy... %s", item_name, log_context)
                raw_extracted_html = fuzzy_func(
                    soup, html_content, debug=debug)
                # Basic check
                if raw_extracted_html and len(raw_extracted_html) > 50:
                    method_used = "Fuzzy"
                else:
                    raw_extracted_html = None

            # --- Clean HREF/Fuzzy Result & Check Word Count ---
            if raw_extracted_html and method_used in ["HREF", "Fuzzy"]:
                try:
                    if debug:
                        logger.debug(
                            "Cleaning %s result from %s method...", item_name, method_used)
                    # Apply full cleaning pipeline to HTML snippet
                    text_no_tables = remove_html_tables(raw_extracted_html)
                    readable_text = get_readable_text_from_html(text_no_tables)
                    # fully_cleaned_text = clean_extracted_text(
                    #     readable_text)  # Use comprehensive cleaner
                    fully_cleaned_text = readable_text

                    final_word_count = len(
                        fully_cleaned_text.split()) if fully_cleaned_text else 0
                    if final_word_count >= MIN_WORD_COUNT_THRESHOLD:
                        final_plain_text = fully_cleaned_text
                        if debug:
                            logger.info("Success: %s via %s. Word count: %d. %s",
                                        item_name, method_used, final_word_count, log_context)
                    else:
                        if debug:
                            logger.warning("Cleaned text for %s (method: %s) has insufficient words (%d < %d). Discarding. %s",
                                           item_name, method_used, final_word_count, MIN_WORD_COUNT_THRESHOLD, log_context)
                        final_plain_text = None  # Mark as insufficient
                except Exception as clean_e:
                    logger.error("Error during final cleaning for %s (method: %s): %s. %s",
                                 item_name, method_used, repr(clean_e), log_context, exc_info=debug)
                    error_occurred = True
                    final_plain_text = None  # Discard on cleaning error

            # --- Attempt 3: Plain Text Regex (if needed) ---
            if not final_plain_text and not error_occurred:
                if method_used not in ["HREF", "Fuzzy"]:
                    if debug:
                        logger.debug(
                            "HREF/Fuzzy failed for %s. Trying Plain Text Regex... %s", item_name, log_context)
                elif debug:
                    logger.debug(
                        "Cleaned HREF/Fuzzy result insufficient for %s. Trying Plain Text Regex... %s", item_name, log_context)

                # --- DEFERRED TEXT PREPARATION (Run only ONCE) ---
                if not full_text_prepared:
                    try:
                        if debug:
                            logger.info(
                                "Performing deferred full text extraction and minimal cleaning ONCE for Regex fallback...")
                        temp_html_no_tables = remove_html_tables(html_content)
                        # Use simpler text extraction for regex fallback
                        temp_soup = BeautifulSoup(temp_html_no_tables, 'lxml')
                        temp_full_plain_text = temp_soup.get_text(
                            separator='\n', strip=True)

                        if temp_full_plain_text:
                            minimally_cleaned_full_text = _minimal_clean_for_regex(
                                temp_full_plain_text)
                            if minimally_cleaned_full_text:
                                part_i_match_inner = PART_I_TEXT_MARKER.search(
                                    minimally_cleaned_full_text)
                                if part_i_match_inner:
                                    content_start_offset_plain = part_i_match_inner.end()
                                    if debug:
                                        logger.debug(
                                            "Found 'PART I' marker in minimally cleaned text at offset %d.", content_start_offset_plain)
                                else:
                                    content_start_offset_plain = 0
                                    if debug:
                                        logger.warning(
                                            "'PART I' marker not found in minimally cleaned text. Regex fallback will search from beginning.")
                                full_text_prepared = True  # Mark as prepared
                            else:
                                if debug:
                                    logger.warning(
                                        "Minimally cleaned full text is empty.")
                                full_text_prepared = True  # Mark as prepared even if empty
                        else:
                            if debug:
                                logger.warning(
                                    "Could not extract readable plain text for minimal cleaning.")
                            full_text_prepared = True  # Mark as prepared even if empty
                    except Exception as prep_e:
                        logger.error("Error during deferred text preparation: %s. %s", repr(
                            prep_e), log_context, exc_info=debug)
                        error_occurred = True
                        minimally_cleaned_full_text = None
                    # Mark as prepared even if it failed, to avoid retrying within the same run
                    full_text_prepared = True
                # --- END DEFERRED TEXT PREPARATION ---

                if minimally_cleaned_full_text and not error_occurred:
                    # Call the regex function with the minimally cleaned text
                    final_plain_text = regex_plain_text_func(
                        minimally_cleaned_full_text, content_start_offset_plain, debug=debug)
                    if final_plain_text:
                        method_used = "Plain Text Regex"
                        # Word count check was already done inside _extract_item_plain_text_regex
                        # Result is already plain text, no further cleaning needed.
                        if debug:
                            logger.info(
                                "Success: %s via Plain Text Regex. %s", item_name, log_context)
                    else:
                        if method_used != "All Failed":
                            method_used = "All Failed"
                        if debug:
                            logger.warning(
                                "Plain Text Regex failed for %s. %s", item_name, log_context)
                else:
                    if method_used != "All Failed":
                        method_used = "All Failed"
                    if debug and not error_occurred:
                        logger.warning(
                            "Skipping Plain Text Regex for %s because minimally cleaned text was not available/prepared. %s", item_name, log_context)

            # --- Final Checks ---
            final_plain_text = get_readable_text_from_html(final_plain_text)
            return final_plain_text  # Return the final plain text or None

        except Exception as e:
            logger.error("Unhandled exception during %s extraction attempt (method: %s): %s. %s",
                         item_name, method_used, repr(e), log_context, exc_info=debug)
            error_occurred = True
            return None
        finally:
            results[f"{item_name.lower().replace(' ', '').replace('.', '')}_error"] = error_occurred

    # --- Perform Extraction for Each Item ---
    results["item1_text"] = attempt_extraction(
        "Item 1", extract_item_1_href, extract_item_1_fuzzy, extract_item_1_plain_text_regex)
    results["item1a_text"] = attempt_extraction(
        "Item 1A", extract_item_1a_href, extract_item_1a_fuzzy, extract_item_1a_plain_text_regex)
    results["item7_text"] = attempt_extraction(
        "Item 7", extract_item_7_href, extract_item_7_fuzzy, extract_item_7_plain_text_regex)

    # Log final status
    if debug:
        final_status_log = f"Extraction summary for {log_context}: "
        final_status_log += f"Item1={'OK' if results['item1_text'] else 'Failed'}{'(Error)' if results['item1_error'] else ''}, "
        final_status_log += f"Item1A={'OK' if results['item1a_text'] else 'Failed'}{'(Error)' if results['item1a_error'] else ''}, "
        final_status_log += f"Item7={'OK' if results['item7_text'] else 'Failed'}{'(Error)' if results['item7_error'] else ''}"
        logger.info(final_status_log)

    return results
