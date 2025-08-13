"""
Analysis Module (Step 1) for University AI Readiness Proposal Generation System
Single responsibility: Step 1 processing - Extract comprehensive institutional insights from survey data
Based on PRD section 3.1 (Analysis Module) and 6.1 (Step 1 Validation)
"""

import logging
from typing import Dict, Any, Tuple
from pathlib import Path
from langchain_openai import ChatOpenAI
from .prompts.analysis_prompt import format_topic_analysis_prompt
from .input_data_processor import AnalysisInputProcessor
from .proposal_file_processor import save_formatted_prompt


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
        # Use analysis input processor to prepare data for analysis (now returns dict by topic)
        input_processor = AnalysisInputProcessor()
        topic_data_dict = input_processor.format_inputs_for_analysis(
            shared_state.input_files.quantitative_data_path,
            shared_state.input_files.qualitative_analysis_path
        )
        
        # Store topic data dictionary in shared state (replaces complete survey text)
        shared_state.processed_content.complete_formatted_survey_data = topic_data_dict
        
        # Process each topic separately with validation and collect prompts
        topic_analyses = []
        all_topic_prompts = []
        
        for topic, topic_markdown in topic_data_dict.items():
            logging.info(f"Processing topic: {topic}")
            
            # Format the topic prompt and collect it
            analysis_prompt = format_topic_analysis_prompt(topic_markdown)
            prompt_section = f"{'='*60}\nTOPIC: {topic}\n{'='*60}\n\n{analysis_prompt}\n\n"
            all_topic_prompts.append(prompt_section)
            
            # Process the topic analysis
            topic_analysis = process_topic_analysis(topic_markdown, system_config, topic)
            topic_analyses.append(topic_analysis)
        
        # Save combined prompts if enabled
        output_dir = getattr(shared_state, 'output_dir', None)
        if (output_dir and system_config.get('file_processing', {}).get('save_prompts', False)):
            combined_prompt = "\n".join(all_topic_prompts)
            save_formatted_prompt(Path(output_dir), 1, combined_prompt)
        
        # Concatenate all topic analyses
        analysis_output = _concatenate_topic_analyses(topic_analyses)
        
        logging.info("Step 1 analysis completed successfully")
        return analysis_output
        
    except Exception as e:
        error_message = f"Step 1 analysis failed: {str(e)}"
        logging.error(error_message)
        raise ValueError(error_message)


def process_topic_analysis(topic_markdown: str, system_config: Dict[str, Any], topic_name: str = "Unknown") -> str:
    """
    Process analysis for a single topic with validation
    
    Args:
        topic_markdown: Formatted markdown data for single topic
        system_config: System configuration for LLM
        topic_name: Name of the topic being processed (for validation error messages)
        
    Returns:
        Analysis output for the topic
    """
    try:
        # Format the topic analysis prompt
        analysis_prompt = format_topic_analysis_prompt(topic_markdown)
        
        # Initialize LLM with system configuration
        llm = ChatOpenAI(
            model=system_config['llm_settings']['model'],
            temperature=system_config['llm_settings']['temperature'],
            max_tokens=system_config['llm_settings']['max_tokens'],
            timeout=system_config['llm_settings']['timeout']
        )
        
        # Execute LLM call
        logging.info(f"Executing LLM call for topic analysis generation: {topic_name}")
        response = llm.invoke(analysis_prompt)
        topic_analysis = response.content
        
        # # Debug logging: Print the actual LLM output
        # logging.info(f"=== DEBUG: Topic Analysis Output for '{topic_name}' ===")
        # logging.info(f"Output length: {len(topic_analysis)} characters")
        # logging.info("First 1000 characters:")
        # logging.info(topic_analysis[:1000])
        # logging.info("=== END DEBUG OUTPUT ===")
        
        # # Validate the topic analysis output
        # logging.info(f"Starting validation for topic: {topic_name}")

        validation_passed, validation_error = _validate_topic_analysis(
            topic_analysis, 
            system_config['validation_settings']['topic_validation']
        )
        
        if not validation_passed:
            raise ValueError(f"Topic analysis validation failed: {validation_error}")
        
        logging.info(f"Topic analysis completed and validated successfully: {topic_name}")
        return topic_analysis
        
    except Exception as e:
        error_message = f"Topic analysis failed for '{topic_name}': {str(e)}"
        logging.error(error_message)
        raise ValueError(error_message)


def _concatenate_topic_analyses(topic_analyses: list) -> str:
    """
    Concatenate multiple topic analyses into final report
    
    Args:
        topic_analyses: List of topic analysis strings
        
    Returns:
        Combined analysis report
    """
    if not topic_analyses:
        return ""
    
    return '\n\n---\n\n'.join(topic_analyses)


def _validate_topic_analysis(topic_analysis: str, validation_config: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Single responsibility: Validate individual topic analysis output structure and content
    Based on per-topic analysis structure from analysis_topic_prompt.txt
    
    Structure Requirements:
    - Section A present: "Topic Analysis" with institutional patterns and challenges for this topic
    - Section B present: "Stakeholder Perspective Analysis" with stakeholder-specific insights for this topic
    
    Content Thresholds:
    - Section A: Minimum characters for comprehensive topic analysis coverage
    - Section B: Minimum characters for stakeholder differentiation within topic
    """
    
    try:
        # # Debug: Log what we're looking for vs what we have
        # logging.info(f"=== VALIDATION DEBUG ===")
        # logging.info(f"Looking for: '## A. Topic Analysis'")
        # logging.info(f"Looking for: '## B. Stakeholder Perspective Analysis'")
        
        # Find required sections in the topic analysis
        a_start = topic_analysis.find("# A. Topic Analysis")
        b_start = topic_analysis.find("# B. Stakeholder Perspective Analysis")
        
        # logging.info(f"Section A found at position: {a_start}")
        # logging.info(f"Section B found at position: {b_start}")
        
        # # Log first few lines to see actual structure
        # lines = topic_analysis.split('\n')[:10]
        # logging.info("First 10 lines of output:")
        # for i, line in enumerate(lines):
        #     logging.info(f"Line {i+1}: {repr(line)}")
        # logging.info(f"=== END VALIDATION DEBUG ===")
        
        # Validate Section A presence and content
        if a_start == -1:
            return False, "Missing required section: # A. Topic Analysis"
        
        # Extract Section A content (from A start to B start, or end if B missing)
        a_end = b_start if b_start != -1 else len(topic_analysis)
        section_a_content = topic_analysis[a_start:a_end].strip()
        
        # Remove section header for length calculation
        a_content_only = _remove_section_header(section_a_content)
        if len(a_content_only) < validation_config["topic_a_min_chars"]:
            return False, f"Section A too short: {len(a_content_only)} chars (minimum: {validation_config['topic_a_min_chars']})"
        
        # Validate Section B presence and content
        if b_start == -1:
            return False, "Missing required section: # B. Stakeholder Perspective Analysis"
        
        # Extract Section B content (from B start to end)
        section_b_content = topic_analysis[b_start:].strip()
        
        # Remove section header for length calculation
        b_content_only = _remove_section_header(section_b_content)
        if len(b_content_only) < validation_config["topic_b_min_chars"]:
            return False, f"Section B too short: {len(b_content_only)} chars (minimum: {validation_config['topic_b_min_chars']})"
        
        return True, ""
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"




def _remove_section_header(section_text: str) -> str:
    """
    Single responsibility: Remove the section header line to get pure content
    Helper function for accurate content length validation
    """
    first_newline = section_text.find('\n')
    return section_text[first_newline + 1:].strip() if first_newline != -1 else ""