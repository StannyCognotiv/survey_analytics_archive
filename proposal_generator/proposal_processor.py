"""
Proposal Module (Step 3) for University AI Readiness Proposal Generation System
Single responsibility: Step 3 processing - Generate targeted solution proposals addressing identified institutional challenges
Based on PRD section 3.3 (Proposal Module) and 6.3 (Step 3 Validation)
"""

import json
import logging
from typing import Dict, Any, Tuple
from pathlib import Path
from langchain_openai import ChatOpenAI
from .prompts.proposal_prompt import format_proposal_prompt
from .proposal_utils import clean_and_parse_json
from .proposal_file_processor import save_formatted_prompt


def process_proposal_step(shared_state, system_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Single responsibility: Execute Step 3 proposal generation with complex JSON validation
    
    Processing Responsibilities (PRD section 3.3):
    - Develop transformation needs for 3 primary stakeholder groups (Leadership, Faculty, Operations/Admin)
    - Create 4-6 integrated AI platform solutions addressing specific institutional gaps
    - Design implementation phases with realistic timelines and success metrics
    - Generate measurable ROI frameworks and institutional KPIs
    
    Input Requirements: Institutional profile from Step 2, Complete analysis context from Step 1
    Returns: Structured JSON containing transformation needs, AI platform solutions, success metrics
    """
    logging.info("Starting Step 3: Proposal Module")
    
    try:
        # Get Step 1 and Step 2 outputs
        step1_analysis = shared_state.processed_content.step1_analysis_output
        step2_profile = shared_state.processed_content.step2_profile_output
        
        if not step1_analysis:
            raise ValueError("Step 1 analysis output not available for Step 3 processing")
        if not step2_profile:
            raise ValueError("Step 2 profile output not available for Step 3 processing")
        
        # Convert Step 2 profile dict to string for prompt formatting
        step2_profile_str = json.dumps(step2_profile, indent=2)
        
        # Format the proposal prompt with Step 1 & 2 data
        proposal_prompt = format_proposal_prompt(step1_analysis, step2_profile_str)
        
        # Save formatted prompt if enabled and output directory available
        output_dir = getattr(shared_state, 'output_dir', None)
        if (output_dir and 
            system_config.get('file_processing', {}).get('save_prompts', False)):
            save_formatted_prompt(Path(output_dir), 3, proposal_prompt)
        
        # Initialize LLM with system configuration
        llm = ChatOpenAI(
            model=system_config['llm_settings']['model'],
            temperature=system_config['llm_settings']['temperature'],
            max_tokens=system_config['llm_settings']['max_tokens'],
            timeout=system_config['llm_settings']['timeout']
        )
        
        # Execute LLM call
        logging.info("Executing LLM call for proposal generation")
        response = llm.invoke(proposal_prompt)
        proposal_response = response.content
        
        # Parse JSON response with cleaning
        try:
            proposal_json = clean_and_parse_json(proposal_response)
        except ValueError as e:
            raise ValueError(f"Invalid JSON response from proposal generation: {e}")
        
        # Validate proposal output
        validation_passed, validation_error = _validate_proposal_output(
            proposal_json,
            system_config['validation_settings']['step3_validation']
        )
        
        if not validation_passed:
            raise ValueError(f"Proposal validation failed: {validation_error}")
        
        logging.info("Step 3 proposal completed successfully")
        return proposal_json
        
    except Exception as e:
        error_message = f"Step 3 proposal failed: {str(e)}"
        logging.error(error_message)
        raise ValueError(error_message)


def _validate_proposal_output(proposal_json: Dict[str, Any], validation_config: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Single responsibility: Validate Step 3 proposal output structure and content
    Based on PRD section 6.3 - Step 3 (Proposal) Validation
    
    JSON Structure Requirements:
    - Valid JSON format with complete transformation_needs, ai_platform_solutions, success_metrics sections
    
    Transformation Needs Requirements:
    - Stakeholder groups: Exactly 3 groups (Leadership, Faculty, Operations/Admin)
    - Each group contains: target_group, identified_needs (≥5 items), target_capabilities, implementation_phases (exactly 3), success_metrics
    
    Platform Solutions Requirements:
    - Solution count: ≥4 platform solutions
    - Each solution contains: solution_name, identified_needs (≥3 items), core_features (≥3 items), advanced_capabilities (≥2 items), expected_impact, roi_framework
    
    Success Metrics Requirements:
    - Both institutional_kpis and stakeholder_outcomes arrays present with substantive content
    """
    
    try:
        # Check required root sections (PRD section 6.3)
        required_sections = ['transformation_needs', 'ai_platform_solutions', 'success_metrics']
        
        for section in required_sections:
            if section not in proposal_json:
                return False, f"Missing required section: {section}"
        
        # Validate transformation needs
        validation_passed, error = _validate_transformation_needs(
            proposal_json['transformation_needs'],
            validation_config['required_stakeholder_groups'],
            validation_config['min_identified_needs_per_group'],
            validation_config['required_implementation_phases']
        )
        if not validation_passed:
            return False, error
        
        # Validate AI platform solutions
        validation_passed, error = _validate_platform_solutions(
            proposal_json['ai_platform_solutions'],
            validation_config['min_platform_solutions'],
            validation_config['min_identified_needs_per_solution']
        )
        if not validation_passed:
            return False, error
        
        # Validate success metrics
        validation_passed, error = _validate_success_metrics(proposal_json['success_metrics'])
        if not validation_passed:
            return False, error
        
        return True, ""
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"


def _validate_transformation_needs(transformation_needs: Dict[str, Any], 
                                 required_groups: int,
                                 min_needs_per_group: int,
                                 required_phases: int) -> Tuple[bool, str]:
    """
    Single responsibility: Validate transformation needs section structure
    Based on PRD section 6.3 transformation needs requirements
    """
    if not isinstance(transformation_needs, dict):
        return False, "transformation_needs must be an object"
    
    if 'stakeholder_groups' not in transformation_needs:
        return False, "transformation_needs missing stakeholder_groups array"
    
    stakeholder_groups = transformation_needs['stakeholder_groups']
    if not isinstance(stakeholder_groups, list):
        return False, "stakeholder_groups must be an array"
    
    if len(stakeholder_groups) != required_groups:
        return False, f"Must have exactly {required_groups} stakeholder groups (found {len(stakeholder_groups)})"
    
    required_group_fields = ['target_group', 'identified_needs', 'target_capabilities', 'implementation_phases', 'success_metrics']
    
    for i, group in enumerate(stakeholder_groups):
        if not isinstance(group, dict):
            return False, f"stakeholder_groups[{i}] must be an object"
        
        # Check required fields
        for field in required_group_fields:
            if field not in group:
                return False, f"stakeholder_groups[{i}] missing required field: {field}"
        
        # Validate target_group name
        if not group['target_group'] or len(group['target_group'].strip()) < 5:
            return False, f"stakeholder_groups[{i}].target_group is empty or too short"
        
        # Validate identified_needs array
        if not isinstance(group['identified_needs'], list) or len(group['identified_needs']) < min_needs_per_group:
            return False, f"stakeholder_groups[{i}].identified_needs must be array with at least {min_needs_per_group} items"
        
        for j, need in enumerate(group['identified_needs']):
            if not need or len(need.strip()) < 30:
                return False, f"stakeholder_groups[{i}].identified_needs[{j}] is empty or too short (minimum 30 characters)"
        
        # Validate target_capabilities array
        if not isinstance(group['target_capabilities'], list) or len(group['target_capabilities']) < 2:
            return False, f"stakeholder_groups[{i}].target_capabilities must be array with at least 2 items"
        
        # Validate implementation_phases array
        if not isinstance(group['implementation_phases'], list) or len(group['implementation_phases']) != required_phases:
            return False, f"stakeholder_groups[{i}].implementation_phases must be array with exactly {required_phases} phases"
        
        for j, phase in enumerate(group['implementation_phases']):
            if not phase or len(phase.strip()) < 20:
                return False, f"stakeholder_groups[{i}].implementation_phases[{j}] is empty or too short (minimum 20 characters)"
        
        # Validate success_metrics array
        if not isinstance(group['success_metrics'], list) or len(group['success_metrics']) < 2:
            return False, f"stakeholder_groups[{i}].success_metrics must be array with at least 2 items"
    
    return True, ""


def _validate_platform_solutions(ai_platform_solutions: Dict[str, Any],
                                min_solutions: int,
                                min_needs_per_solution: int) -> Tuple[bool, str]:
    """
    Single responsibility: Validate AI platform solutions section structure
    Based on PRD section 6.3 platform solutions requirements
    """
    if not isinstance(ai_platform_solutions, dict):
        return False, "ai_platform_solutions must be an object"
    
    if 'platform_solutions' not in ai_platform_solutions:
        return False, "ai_platform_solutions missing platform_solutions array"
    
    platform_solutions = ai_platform_solutions['platform_solutions']
    if not isinstance(platform_solutions, list):
        return False, "platform_solutions must be an array"
    
    if len(platform_solutions) < min_solutions:
        return False, f"Must have at least {min_solutions} platform solutions (found {len(platform_solutions)})"
    
    required_solution_fields = ['solution_name', 'identified_needs', 'core_features', 'advanced_capabilities', 'expected_impact', 'roi_framework']
    
    for i, solution in enumerate(platform_solutions):
        if not isinstance(solution, dict):
            return False, f"platform_solutions[{i}] must be an object"
        
        # Check required fields
        for field in required_solution_fields:
            if field not in solution:
                return False, f"platform_solutions[{i}] missing required field: {field}"
        
        # Validate solution_name
        if not solution['solution_name'] or len(solution['solution_name'].strip()) < 10:
            return False, f"platform_solutions[{i}].solution_name is empty or too short"
        
        # Validate identified_needs array
        if not isinstance(solution['identified_needs'], list) or len(solution['identified_needs']) < min_needs_per_solution:
            return False, f"platform_solutions[{i}].identified_needs must be array with at least {min_needs_per_solution} items"
        
        # Validate core_features array (≥3 items)
        if not isinstance(solution['core_features'], list) or len(solution['core_features']) < 2:
            return False, f"platform_solutions[{i}].core_features must be array with at least 2 items"
        
        # Validate advanced_capabilities array (≥2 items)
        if not isinstance(solution['advanced_capabilities'], list) or len(solution['advanced_capabilities']) < 2:
            return False, f"platform_solutions[{i}].advanced_capabilities must be array with at least 2 items"
        
        # Validate expected_impact and roi_framework
        for field in ['expected_impact', 'roi_framework']:
            if not solution[field] or len(solution[field].strip()) < 30:
                return False, f"platform_solutions[{i}].{field} is empty or too short (minimum 30 characters)"
    
    return True, ""


def _validate_success_metrics(success_metrics: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Single responsibility: Validate success metrics section structure
    Based on PRD section 6.3 success metrics requirements
    """
    if not isinstance(success_metrics, dict):
        return False, "success_metrics must be an object"
    
    required_metrics_fields = ['institutional_kpis', 'stakeholder_outcomes']
    
    for field in required_metrics_fields:
        if field not in success_metrics:
            return False, f"success_metrics missing required field: {field}"
        
        if not isinstance(success_metrics[field], list):
            return False, f"success_metrics.{field} must be an array"
        
        if len(success_metrics[field]) < 3:
            return False, f"success_metrics.{field} must have at least 3 items"
        
        # Check that items are not empty
        for i, item in enumerate(success_metrics[field]):
            if not item or len(item.strip()) < 20:
                return False, f"success_metrics.{field}[{i}] is empty or too short (minimum 20 characters)"
    
    return True, ""