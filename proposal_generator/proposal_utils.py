"""
Utility functions for University AI Readiness Proposal Generation System
General-purpose utilities for response processing and data handling
"""

import json
import re
from typing import Dict, Any


def clean_json_simple(raw_output: str) -> str:
    """
    Minimal JSON cleaner for simple cases
    
    Args:
        raw_output: Raw LLM response that may contain markdown code blocks
        
    Returns:
        Cleaned JSON string ready for parsing
    """
    # Extract from code blocks
    if '```' in raw_output:
        content = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_output, re.DOTALL)
        if content:
            raw_output = content.group(1)
    
    # Remove trailing commas and truncated arrays
    cleaned = re.sub(r',(\s*[}\]])', r'\1', raw_output)
    cleaned = re.sub(r'\[\.\.\..*?\]', '[]', cleaned)
    
    return cleaned


def clean_and_parse_json(raw_output: str) -> Dict[str, Any]:
    """
    Clean and parse JSON response from LLM
    
    Args:
        raw_output: Raw LLM response that may contain markdown code blocks
        
    Returns:
        Parsed JSON as dictionary
        
    Raises:
        ValueError: If the cleaned response is not valid JSON
    """
    try:
        cleaned_json = clean_json_simple(raw_output)
        return json.loads(cleaned_json)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response after cleaning: {e}")