"""
Profile Module (Step 2) for University AI Readiness Proposal Generation System
Single responsibility: Step 2 processing - Transform comprehensive analysis into executive-ready institutional profile
Based on PRD section 3.2 (Profile Module) and 6.2 (Step 2 Validation)
"""

import json
import logging
from typing import Dict, Any, Tuple
from pathlib import Path
from langchain_openai import ChatOpenAI
from .prompts.profile_prompt import format_profile_prompt
from .proposal_utils import clean_and_parse_json
from .proposal_file_processor import save_formatted_prompt


def process_profile_step(shared_state, system_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Single responsibility: Execute Step 2 profile generation with JSON validation
    
    Processing Responsibilities (PRD section 3.2):
    - Extract 5-6 most significant institutional strengths based on analysis evidence
    - Identify 5-6 critical development areas requiring immediate attention for AI readiness
    - Create executive summary synthesizing survey scope and key institutional patterns
    - Generate strategic AI readiness overview with positioning for partnership potential
    
    Input Requirements: Complete analysis output from Step 1
    Returns: Structured JSON containing executive summary, strengths, development areas, AI readiness overview
    """
    logging.info("Starting Step 2: Profile Module")
    
    try:
        # Get Step 1 analysis output
        step1_analysis = shared_state.processed_content.step1_analysis_output
        if not step1_analysis:
            raise ValueError("Step 1 analysis output not available for Step 2 processing")
        
        # Format the profile prompt with Step 1 analysis
        profile_prompt = format_profile_prompt(step1_analysis)
        
        # Save formatted prompt if enabled and output directory available
        output_dir = getattr(shared_state, 'output_dir', None)
        if (output_dir and 
            system_config.get('file_processing', {}).get('save_prompts', False)):
            save_formatted_prompt(Path(output_dir), 2, profile_prompt)
        
        # Initialize LLM with system configuration
        llm = ChatOpenAI(
            model=system_config['llm_settings']['model'],
            temperature=system_config['llm_settings']['temperature'],
            max_tokens=system_config['llm_settings']['max_tokens'],
            timeout=system_config['llm_settings']['timeout']
        )
        
        # Execute LLM call
        logging.info("Executing LLM call for profile generation")
        response = llm.invoke(profile_prompt)
        profile_response = response.content
        
        # Parse JSON response with cleaning
        try:
            profile_json = clean_and_parse_json(profile_response)
        except ValueError as e:
            raise ValueError(f"Invalid JSON response from profile generation: {e}")
        
        # Validate profile output
        validation_passed, validation_error = _validate_profile_output(
            profile_json,
            system_config['validation_settings']['step2_validation']
        )
        
        if not validation_passed:
            raise ValueError(f"Profile validation failed: {validation_error}")
        
        logging.info("Step 2 profile completed successfully")
        return profile_json
        
    except Exception as e:
        error_message = f"Step 2 profile failed: {str(e)}"
        logging.error(error_message)
        raise ValueError(error_message)


def _validate_profile_output(profile_json: Dict[str, Any], validation_config: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Single responsibility: Validate Step 2 profile output structure and content
    Based on PRD section 6.2 - Step 2 (Profile) Validation
    
    JSON Structure Requirements:
    - Valid JSON format with proper syntax and complete nested structures
    - Required root fields: executive_summary, key_strengths, priority_development_areas, ai_readiness_overview
    
    Content Minimums:
    - Key strengths: ≥5 items, each containing name (not empty), insights (≥3 items), supporting_data (≥3 items), strategic_impact (not empty)
    - Priority development areas: ≥5 items, each containing name (not empty), insights (≥3 items), supporting_data (≥3 items), strategic_impact (not empty)
    - Executive summary: Substantive content, not empty placeholder
    - AI readiness overview: Both institutional_strengths and development_opportunities arrays with meaningful content
    """
    
    try:
        # Check required root fields (PRD section 6.2)
        required_root_fields = ['executive_summary', 'key_strengths', 'priority_development_areas', 'ai_readiness_overview']
        
        for field in required_root_fields:
            if field not in profile_json:
                return False, f"Missing required root field: {field}"
        
        # Validate executive summary
        if not profile_json['executive_summary'] or len(profile_json['executive_summary'].strip()) < 50:
            return False, "Executive summary is empty or too short (minimum 50 characters)"
        
        # Validate key strengths
        validation_passed, error = _validate_strength_development_items(
            profile_json['key_strengths'], 
            'key_strengths',
            validation_config['min_key_strengths'],
            validation_config['min_insights_per_item'],
            validation_config['min_supporting_data_per_item']
        )
        if not validation_passed:
            return False, error
        
        # Validate priority development areas  
        validation_passed, error = _validate_strength_development_items(
            profile_json['priority_development_areas'],
            'priority_development_areas', 
            validation_config['min_development_areas'],
            validation_config['min_insights_per_item'],
            validation_config['min_supporting_data_per_item']
        )
        if not validation_passed:
            return False, error
        
        # Validate AI readiness overview
        ai_overview = profile_json['ai_readiness_overview']
        if not isinstance(ai_overview, dict):
            return False, "ai_readiness_overview must be an object"
        
        required_overview_fields = ['institutional_strengths', 'development_opportunities']
        for field in required_overview_fields:
            if field not in ai_overview:
                return False, f"Missing ai_readiness_overview field: {field}"
            
            if not isinstance(ai_overview[field], list) or len(ai_overview[field]) < 3:
                return False, f"ai_readiness_overview.{field} must be array with at least 3 items"
            
            # Check that items are not empty
            for item in ai_overview[field]:
                if not item or len(item.strip()) < 10:
                    return False, f"ai_readiness_overview.{field} contains empty or too short items"
        
        return True, ""
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"


def _validate_strength_development_items(items: list, 
                                       section_name: str,
                                       min_items: int,
                                       min_insights: int, 
                                       min_supporting_data: int) -> Tuple[bool, str]:
    """
    Single responsibility: Validate key strengths or priority development areas structure
    Based on PRD section 6.2 content minimums
    """
    if not isinstance(items, list):
        return False, f"{section_name} must be an array"
    
    if len(items) < min_items:
        return False, f"{section_name} must contain at least {min_items} items (found {len(items)})"
    
    required_fields = ['name', 'insights', 'supporting_data', 'strategic_impact']
    
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            return False, f"{section_name}[{i}] must be an object"
        
        # Check required fields exist
        for field in required_fields:
            if field not in item:
                return False, f"{section_name}[{i}] missing required field: {field}"
        
        # Validate name is not empty
        if not item['name'] or len(item['name'].strip()) < 5:
            return False, f"{section_name}[{i}].name is empty or too short"
        
        # Validate insights array
        if not isinstance(item['insights'], list) or len(item['insights']) < min_insights:
            return False, f"{section_name}[{i}].insights must be array with at least {min_insights} items"
        
        for j, insight in enumerate(item['insights']):
            if not insight or len(insight.strip()) < 20:
                return False, f"{section_name}[{i}].insights[{j}] is empty or too short (minimum 20 characters)"
        
        # Validate supporting_data array
        if not isinstance(item['supporting_data'], list) or len(item['supporting_data']) < min_supporting_data:
            return False, f"{section_name}[{i}].supporting_data must be array with at least {min_supporting_data} items"
        
        for j, data in enumerate(item['supporting_data']):
            if not data or len(data.strip()) < 10:
                return False, f"{section_name}[{i}].supporting_data[{j}] is empty or too short (minimum 10 characters)"
        
        # Validate strategic_impact is not empty
        if not item['strategic_impact'] or len(item['strategic_impact'].strip()) < 30:
            return False, f"{section_name}[{i}].strategic_impact is empty or too short (minimum 30 characters)"
    
    return True, ""