"""
Analysis Module (Step 1) for University AI Readiness Proposal Generation System
Single responsibility: Step 1 processing - Extract comprehensive institutional insights from survey data
Based on PRD section 3.1 (Analysis Module) and 6.1 (Step 1 Validation)
"""

import logging
from typing import Dict, Any, Tuple
from langchain_openai import ChatOpenAI
from .prompts.analysis_prompt import format_analysis_prompt
from .input_data_processor import AnalysisInputProcessor


def process_analysis_step(shared_state, system_config: Dict[str, Any]) -> str:
    """
    Single responsibility: Execute Step 1 analysis with input formatting and validation
    
    Processing Responsibilities (PRD section 3.1):
    - Load and structure survey data into analysis-ready format
    - Convert CSV data into structured text optimized for LLM processing
    - Integrate qualitative analysis results with quantitative findings
    - Generate comprehensive institutional analysis following predefined framework
    
    Returns: Complete analysis text output for Step 2
    """
    logging.info("Starting Step 1: Analysis Module")
    
    try:
        # Use analysis input processor to prepare data for analysis
        input_processor = AnalysisInputProcessor()
        complete_formatted_survey_data = input_processor.format_inputs_for_analysis(
            shared_state.input_files.survey_instrument_path,
            shared_state.input_files.quantitative_data_path,
            shared_state.input_files.qualitative_analysis_path
        )
        
        # Store complete formatted survey data in shared state
        shared_state.processed_content.complete_formatted_survey_data = complete_formatted_survey_data
        
        # Format the analysis prompt with complete survey data
        analysis_prompt = format_analysis_prompt(complete_formatted_survey_data)
        
        # Initialize LLM with system configuration
        llm = ChatOpenAI(
            model=system_config['llm_settings']['model'],
            temperature=system_config['llm_settings']['temperature'],
            max_tokens=system_config['llm_settings']['max_tokens'],
            timeout=system_config['llm_settings']['timeout']
        )
        
        # Execute LLM call
        logging.info("Executing LLM call for analysis generation")
        response = llm.invoke(analysis_prompt)
        analysis_output = response.content
        
        # Validate analysis output
        validation_passed, validation_error = _validate_analysis_output(
            analysis_output, 
            system_config['validation_settings']['step1_validation']
        )
        
        if not validation_passed:
            raise ValueError(f"Analysis validation failed: {validation_error}")
        
        logging.info("Step 1 analysis completed successfully")
        return analysis_output
        
    except Exception as e:
        error_message = f"Step 1 analysis failed: {str(e)}"
        logging.error(error_message)
        raise ValueError(error_message)


def _validate_analysis_output(analysis_output: str, validation_config: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Single responsibility: Validate Step 1 analysis output structure and content
    Based on PRD section 6.1 - Step 1 (Analysis) Validation
    
    Structure Requirements:
    - Section A present: "Sectional Analysis" with institutional patterns and challenges
    - Section B present: "Stakeholder Perspective Analysis" with group-specific insights  
    - Section C present: "Institutional Strengths" with evidence-based assessment
    - Section C present: "Critical Weaknesses" with systematic barrier identification
    
    Content Thresholds:
    - Section A: Minimum 500 characters (comprehensive analysis coverage)
    - Section B: Minimum 300 characters (stakeholder differentiation)  
    - Section C Strengths: Minimum 200 characters (meaningful strength identification)
    - Section C Weaknesses: Minimum 200 characters (critical gap analysis)
    """
    
    try:
        # Extract all sections sequentially
        sections = _extract_sections_sequentially(analysis_output)
        
        # Validate each required section
        validation_map = {
            "A": ("## A. Sectional Analysis", validation_config["section_a_min_chars"]),
            "B": ("## B. Stakeholder Perspective Analysis", validation_config["section_b_min_chars"]),
            "Strengths": ("### Institutional Strengths", validation_config["section_c_strengths_min_chars"]),
            "Weaknesses": ("### Critical Weaknesses", validation_config["section_c_weaknesses_min_chars"])
        }
        
        for section_key, (section_name, min_chars) in validation_map.items():
            if section_key not in sections or not sections[section_key]:
                return False, f"Missing required section: {section_name}"
            
            # Remove section header from content for length calculation
            content = _remove_section_header(sections[section_key])
            if len(content) < min_chars:
                return False, f"Section {section_name} too short: {len(content)} chars (minimum: {min_chars})"
        
        return True, ""
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"


def _extract_sections_sequentially(analysis_output: str) -> Dict[str, str]:
    """
    Single responsibility: Extract all sections in their expected sequential order
    Simplicity first: Leverages known section order for reliable boundary detection
    """
    sections = {}
    
    # Find all section start positions
    a_start = analysis_output.find("## A. Sectional Analysis")
    b_start = analysis_output.find("## B. Stakeholder Perspective Analysis") 
    c_start = analysis_output.find("## C. Overall Assessment")
    strengths_start = analysis_output.find("### Institutional Strengths")
    weaknesses_start = analysis_output.find("### Critical Weaknesses")
    
    # Extract Section A (from A start to B start, or end if B missing)
    if a_start != -1:
        a_end = b_start if b_start != -1 else len(analysis_output)
        sections["A"] = analysis_output[a_start:a_end].strip()
    
    # Extract Section B (from B start to C start, or end if C missing)  
    if b_start != -1:
        b_end = c_start if c_start != -1 else len(analysis_output)
        sections["B"] = analysis_output[b_start:b_end].strip()
    
    # Extract Strengths (from Strengths start to Weaknesses start, or end)
    if strengths_start != -1:
        strengths_end = weaknesses_start if weaknesses_start != -1 else len(analysis_output)
        sections["Strengths"] = analysis_output[strengths_start:strengths_end].strip()
    
    # Extract Weaknesses (from Weaknesses start to end)
    if weaknesses_start != -1:
        sections["Weaknesses"] = analysis_output[weaknesses_start:].strip()
    
    return sections


def _remove_section_header(section_text: str) -> str:
    """
    Single responsibility: Remove the section header line to get pure content
    Helper function for accurate content length validation
    """
    first_newline = section_text.find('\n')
    return section_text[first_newline + 1:].strip() if first_newline != -1 else ""