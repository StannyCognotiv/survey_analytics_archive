"""
LangGraph Workflow orchestrator for University AI Readiness Proposal Generation System
Single responsibility: Workflow orchestration only, no business logic
Based on PRD section 4.2 - LangGraph Workflow Design
"""

import time
import logging
from pathlib import Path
from typing import Dict, Any
from langgraph.graph import StateGraph
from .workflow_state_models import SharedState, InputFilePaths
from .proposal_file_processor import save_intermediate_result
from .analysis_processor import process_analysis_step
from .profile_processor import process_profile_step
from .proposal_processor import process_proposal_step


def create_workflow(system_config: Dict[str, Any], run_config: Dict[str, Any]) -> StateGraph:
    """
    Single responsibility: Create LangGraph sequential pipeline
    Simplicity first: Basic step-by-step execution with state passing
    
    Sequential Processing Pipeline (PRD section 4.2):
    - Step 1 (Analysis) → Step 2 (Profile) → Step 3 (Proposal)
    - Each step includes built-in validation and retry logic
    - State preservation across retry attempts with incremental improvements
    - Graceful degradation with partial results on persistent failures
    """
    
    def step1_analysis_node(state: SharedState) -> SharedState:
        """
        Single responsibility: Execute Step 1 with retry logic and error handling
        Based on PRD error handling strategy with exponential backoff
        """
        step_number = 1
        max_retries_per_step = system_config['retry_settings']['max_retries_per_step']
        max_total_retries = system_config['retry_settings']['max_total_retries']
        base_delay = system_config['retry_settings']['base_delay']
        
        state.set_step_timing(step_number, start=True)
        
        while state.can_retry_step(step_number, max_retries_per_step, max_total_retries):
            try:
                logging.info(f"Attempting Step 1 analysis (attempt {state.retry_tracking.step1_retry_count + 1})")
                
                # Execute Step 1 processing
                analysis_output = process_analysis_step(state, system_config)
                
                # Store successful result
                state.processed_content.step1_analysis_output = analysis_output
                state.set_step_timing(step_number, start=False)
                
                # Save intermediate result if configured
                if system_config.get('file_processing', {}).get('save_intermediates'):
                    output_dir = getattr(state, 'output_dir', None)
                    if output_dir:
                        save_intermediate_result(Path(output_dir), step_number, analysis_output)
                
                logging.info("Step 1 analysis completed successfully")
                return state
                
            except Exception as e:
                error_message = str(e)
                state.record_step_attempt(step_number, error_message)
                logging.warning(f"Step 1 attempt {state.retry_tracking.step1_retry_count} failed: {error_message}")
                
                # Exponential backoff delay (PRD section 4.2)
                if state.can_retry_step(step_number, max_retries_per_step, max_total_retries):
                    delay = min(base_delay * (2 ** (state.retry_tracking.step1_retry_count - 1)), 
                              system_config['retry_settings'].get('max_delay', 30))
                    logging.info(f"Retrying Step 1 in {delay} seconds...")
                    time.sleep(delay)
        
        # All retries exhausted
        raise ValueError(f"Step 1 analysis failed after {state.retry_tracking.step1_retry_count} attempts. Last error: {state.retry_tracking.step1_errors[-1] if state.retry_tracking.step1_errors else 'Unknown error'}")
    
    def step2_profile_node(state: SharedState) -> SharedState:
        """
        Single responsibility: Execute Step 2 with retry logic and error handling
        """
        step_number = 2
        max_retries_per_step = system_config['retry_settings']['max_retries_per_step']
        max_total_retries = system_config['retry_settings']['max_total_retries']
        base_delay = system_config['retry_settings']['base_delay']
        
        state.set_step_timing(step_number, start=True)
        
        while state.can_retry_step(step_number, max_retries_per_step, max_total_retries):
            try:
                logging.info(f"Attempting Step 2 profile (attempt {state.retry_tracking.step2_retry_count + 1})")
                
                # Execute Step 2 processing
                profile_output = process_profile_step(state, system_config)
                
                # Store successful result
                state.processed_content.step2_profile_output = profile_output
                state.set_step_timing(step_number, start=False)
                
                # Save intermediate result if configured
                if system_config.get('file_processing', {}).get('save_intermediates'):
                    output_dir = getattr(state, 'output_dir', None)
                    if output_dir:
                        save_intermediate_result(Path(output_dir), step_number, profile_output, is_json=True)
                
                logging.info("Step 2 profile completed successfully")
                return state
                
            except Exception as e:
                error_message = str(e)
                state.record_step_attempt(step_number, error_message)
                logging.warning(f"Step 2 attempt {state.retry_tracking.step2_retry_count} failed: {error_message}")
                
                # Exponential backoff delay
                if state.can_retry_step(step_number, max_retries_per_step, max_total_retries):
                    delay = min(base_delay * (2 ** (state.retry_tracking.step2_retry_count - 1)), 
                              system_config['retry_settings'].get('max_delay', 30))
                    logging.info(f"Retrying Step 2 in {delay} seconds...")
                    time.sleep(delay)
        
        # All retries exhausted
        raise ValueError(f"Step 2 profile failed after {state.retry_tracking.step2_retry_count} attempts. Last error: {state.retry_tracking.step2_errors[-1] if state.retry_tracking.step2_errors else 'Unknown error'}")
    
    def step3_proposal_node(state: SharedState) -> SharedState:
        """
        Single responsibility: Execute Step 3 with retry logic and error handling
        """
        step_number = 3
        max_retries_per_step = system_config['retry_settings']['max_retries_per_step']
        max_total_retries = system_config['retry_settings']['max_total_retries']
        base_delay = system_config['retry_settings']['base_delay']
        
        state.set_step_timing(step_number, start=True)
        
        while state.can_retry_step(step_number, max_retries_per_step, max_total_retries):
            try:
                logging.info(f"Attempting Step 3 proposal (attempt {state.retry_tracking.step3_retry_count + 1})")
                
                # Execute Step 3 processing
                proposal_output = process_proposal_step(state, system_config)
                
                # Store successful result
                state.processed_content.step3_proposal_output = proposal_output
                state.set_step_timing(step_number, start=False)
                
                logging.info("Step 3 proposal completed successfully")
                return state
                
            except Exception as e:
                error_message = str(e)
                state.record_step_attempt(step_number, error_message)
                logging.warning(f"Step 3 attempt {state.retry_tracking.step3_retry_count} failed: {error_message}")
                
                # Exponential backoff delay
                if state.can_retry_step(step_number, max_retries_per_step, max_total_retries):
                    delay = min(base_delay * (2 ** (state.retry_tracking.step3_retry_count - 1)), 
                              system_config['retry_settings'].get('max_delay', 30))
                    logging.info(f"Retrying Step 3 in {delay} seconds...")
                    time.sleep(delay)
        
        # All retries exhausted
        raise ValueError(f"Step 3 proposal failed after {state.retry_tracking.step3_retry_count} attempts. Last error: {state.retry_tracking.step3_errors[-1] if state.retry_tracking.step3_errors else 'Unknown error'}")
    
    # Create LangGraph workflow with SharedState schema
    workflow = StateGraph(SharedState)
    
    # Add nodes for each step
    workflow.add_node("step1_analysis", step1_analysis_node)
    workflow.add_node("step2_profile", step2_profile_node)
    workflow.add_node("step3_proposal", step3_proposal_node)
    
    # Define sequential flow
    workflow.add_edge("step1_analysis", "step2_profile")
    workflow.add_edge("step2_profile", "step3_proposal")
    
    # Set entry point
    workflow.set_entry_point("step1_analysis")
    
    return workflow


def execute_workflow(system_config: Dict[str, Any], 
                    run_config: Dict[str, Any],
                    output_dir = None) -> SharedState:
    """
    Single responsibility: Execute complete workflow pipeline with state management
    Minimal impact: Orchestration only - all processing logic in individual modules
    """
    
    # Initialize shared state
    input_files = InputFilePaths(
        survey_instrument_path=run_config['input_files']['survey_instrument_path'],
        quantitative_data_path=run_config['input_files']['quantitative_data_path'],
        qualitative_analysis_path=run_config['input_files']['qualitative_analysis_path']
    )
    
    shared_state = SharedState(
        input_files=input_files,
        system_config=system_config,
        run_config=run_config
    )
    
    # Store output directory in state for intermediate saving
    if output_dir:
        shared_state.output_dir = str(output_dir)
    
    # Create and compile workflow
    workflow = create_workflow(system_config, run_config)
    compiled_workflow = workflow.compile()
    
    try:
        logging.info("Starting workflow execution")
        
        # Execute workflow
        final_state = compiled_workflow.invoke(shared_state)
        
        # Convert dictionary back to SharedState object if needed
        # (LangGraph serializes state to dict during execution)
        if isinstance(final_state, dict):
            try:
                final_state = SharedState(**final_state)
                logging.debug("Converted LangGraph dictionary result back to SharedState object")
            except Exception as e:
                error_message = f"Failed to convert workflow result to SharedState: {str(e)}"
                logging.error(error_message)
                raise ValueError(error_message)
        
        logging.info("Workflow execution completed successfully")
        return final_state
        
    except Exception as e:
        error_message = f"Workflow execution failed: {str(e)}"
        logging.error(error_message)
        raise ValueError(error_message)