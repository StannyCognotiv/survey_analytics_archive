#!/usr/bin/env python3
"""
Proposal Generation API
Provides programmatic interface for proposal generation functionality
"""

import sys
import os
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables early in startup
load_dotenv()

from .proposal_config_loader import (
    load_system_config,
    load_run_config,
    validate_environment_variables,
    validate_input_files
)
from .proposal_file_processor import (
    create_output_directory,
    save_final_output,
    save_run_metadata,
    setup_logging
)
from .proposal_workflow import execute_workflow


def run_proposal_generation(
    quantitative_data_path: str,
    classification_summary_path: Optional[str],
    output_dir: str,
    config_overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Run proposal generation workflow
    
    Args:
        quantitative_data_path: Path to quantitative response data JSON
        classification_summary_path: Path to classification results (optional - None for quantitative-only)
        output_dir: Directory for proposal outputs
        config_overrides: Optional config parameter overrides
    
    Returns:
        dict: Proposal generation results and metadata
        {
            "success": True,
            "final_output": "path/to/final_output.json",
            "metadata": {
                "cost_usd": 0.78,
                "duration_seconds": 367.5,
                "steps_completed": 3,
                "retry_count": 0
            },
            "intermediate_files": {
                "step1_analysis": "path/to/step1_analysis.txt",
                "step2_profile": "path/to/step2_profile.json"
            }
        }
    """
    start_time = time.time()
    
    try:
        print("University AI Readiness Proposal Generation API")
        print("=" * 50)
        
        # Step 1: Validate environment and load configurations
        print("Validating environment variables...")
        validate_environment_variables()
        
        print("Loading system configuration...")
        system_config = load_system_config()
        
        # Create run configuration with provided paths
        print("Creating run configuration...")
        run_config = {
            'input_files': {
                'quantitative_data_path': quantitative_data_path,
                'qualitative_analysis_path': classification_summary_path if classification_summary_path else None
            },
            'output_settings': {
                'output_base_directory': output_dir,
                'json_formatting': {
                    'indent': 2,
                    'ensure_ascii': False
                },
                'save_intermediates': True,
                'include_run_metadata': True,
                'log_level': 'INFO'
            },
            'processing_options': {
                'university_name': 'Survey Analysis',
                'survey_format_notes': 'Standard format',
                'focus_areas': []
            }
        }
        
        # Add validation logic and set analysis mode
        if not classification_summary_path or not os.path.exists(classification_summary_path):
            print("ℹ️  No classification summary provided - running quantitative-only analysis")
            run_config['processing_options']['analysis_mode'] = 'quantitative_only'
        else:
            run_config['processing_options']['analysis_mode'] = 'full_analysis'
        
        # Apply config overrides if provided
        if config_overrides:
            # Deep merge config overrides
            for key, value in config_overrides.items():
                if key in run_config and isinstance(run_config[key], dict) and isinstance(value, dict):
                    run_config[key].update(value)
                else:
                    run_config[key] = value
        
        print("Validating input files...")
        validate_input_files(run_config)
        
        # Step 2: Create output directory and setup logging
        actual_output_dir = create_output_directory(output_dir)
        
        log_level = run_config.get('output_settings', {}).get('log_level', 'INFO')
        setup_logging(actual_output_dir, log_level)
        
        logging.info("Starting University AI Readiness Analysis via API")
        logging.info(f"Quantitative data path: {quantitative_data_path}")
        logging.info(f"Classification summary path: {classification_summary_path}")
        logging.info(f"Output directory: {actual_output_dir}")
        
        # Step 3: Execute workflow
        print("\nExecuting 3-step analysis pipeline...")
        print("Step 1: Analysis → Step 2: Profile → Step 3: Proposal")
        
        final_state = execute_workflow(system_config, run_config, actual_output_dir)
        
        # Step 4: Generate final outputs
        print("\nGenerating final outputs...")
        
        # Save final combined output
        final_output_path = save_final_output(
            actual_output_dir,
            final_state.processed_content.step1_analysis_output,
            final_state.processed_content.step2_profile_output,
            final_state.processed_content.step3_proposal_output
        )
        
        # Save run metadata
        metadata_path = save_run_metadata(actual_output_dir, system_config, run_config, final_state)
        
        # Collect intermediate file paths
        intermediate_files = {}
        intermediates_dir = os.path.join(actual_output_dir, "intermediates")
        if os.path.exists(intermediates_dir):
            step1_path = os.path.join(intermediates_dir, "step1_analysis.txt")
            step2_path = os.path.join(intermediates_dir, "step2_profile.json")
            
            if os.path.exists(step1_path):
                intermediate_files["step1_analysis"] = step1_path
            if os.path.exists(step2_path):
                intermediate_files["step2_profile"] = step2_path
        
        # Collect prompt file paths
        prompts_dir = os.path.join(actual_output_dir, "prompts")
        if os.path.exists(prompts_dir):
            step1_prompt_path = os.path.join(prompts_dir, "step1_analysis_prompt.txt")
            step2_prompt_path = os.path.join(prompts_dir, "step2_profile_prompt.txt")
            step3_prompt_path = os.path.join(prompts_dir, "step3_proposal_prompt.txt")
            
            if os.path.exists(step1_prompt_path):
                intermediate_files["step1_prompt"] = step1_prompt_path
            if os.path.exists(step2_prompt_path):
                intermediate_files["step2_prompt"] = step2_prompt_path
            if os.path.exists(step3_prompt_path):
                intermediate_files["step3_prompt"] = step3_prompt_path
        
        duration = time.time() - start_time
        
        # Success summary
        print("\n" + "=" * 50)
        print("✅ Analysis completed successfully!")
        print(f"📁 Output directory: {actual_output_dir}")
        print(f"📄 Final output: {final_output_path}")
        print(f"📊 Run metadata: {metadata_path}")
        print(f"📝 Run log: {actual_output_dir}/run_log.txt")
        
        if system_config.get('file_processing', {}).get('save_intermediates'):
            print(f"🔍 Intermediate results: {actual_output_dir}/intermediates/")
        
        if system_config.get('file_processing', {}).get('save_prompts'):
            print(f"📝 Formatted prompts: {actual_output_dir}/prompts/")
        
        logging.info("University AI Readiness Analysis completed successfully via API")
        
        # Calculate retry count from final state
        retry_count = 0
        if hasattr(final_state, 'retry_tracking'):
            retry_count = (final_state.retry_tracking.step1_retry_count + 
                          final_state.retry_tracking.step2_retry_count + 
                          final_state.retry_tracking.step3_retry_count)
        
        return {
            "success": True,
            "final_output": final_output_path,
            "metadata": {
                "cost_usd": 0.0,  # TODO: Extract cost from final_state if available
                "duration_seconds": round(duration, 2),
                "steps_completed": 3,
                "retry_count": retry_count,
                "output_directory": actual_output_dir
            },
            "intermediate_files": intermediate_files
        }
        
    except FileNotFoundError as e:
        error_msg = f"File not found: {str(e)}"
        print(f"\n❌ {error_msg}")
        return {
            "success": False,
            "error_message": error_msg,
            "metadata": {
                "duration_seconds": round(time.time() - start_time, 2)
            }
        }
        
    except ValueError as e:
        error_msg = f"Configuration error: {str(e)}"
        print(f"\n❌ {error_msg}")
        return {
            "success": False,
            "error_message": error_msg,
            "metadata": {
                "duration_seconds": round(time.time() - start_time, 2)
            }
        }
        
    except Exception as e:
        error_msg = f"Proposal generation error: {str(e)}"
        print(f"\n❌ {error_msg}")
        logging.error(f"Unexpected error in proposal generation API: {e}", exc_info=True)
        return {
            "success": False,
            "error_message": error_msg,
            "metadata": {
                "duration_seconds": round(time.time() - start_time, 2)
            }
        }


if __name__ == "__main__":
    # Test the API with sample data
    test_result = run_proposal_generation(
        quantitative_data_path="static/inputs/vietnam_responses_survey_data.json",
        classification_summary_path="static/inputs/classification_summary.json",
        output_dir="static/outputs/api_test",
        config_overrides={
            'processing_options': {'university_name': 'Test University'}
        }
    )
    print(f"\nAPI Test Result: {test_result}")