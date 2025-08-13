"""
File processing system for University AI Readiness Proposal Generation System
Single responsibility: Basic file I/O operations and output management
Based on PRD section 5 - File Processing Strategy and section 8.3 - Run Output Management
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any


def create_output_directory(base_output_dir: str = "outputs") -> Path:
    """
    Single responsibility: Create timestamped output directory
    Based on PRD section 8.3 - Run Output Management
    
    Creates: outputs/analysis_YYYY_MM_DD_HH_MM_SS/
    """
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    output_dir = Path(base_output_dir) / f"analysis_{timestamp}"
    
    # Create main output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create intermediates subdirectory
    intermediates_dir = output_dir / "intermediates"
    intermediates_dir.mkdir(exist_ok=True)
    
    # Create prompts subdirectory
    prompts_dir = output_dir / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    
    print(f"Created output directory: {output_dir}")
    return output_dir


def save_intermediate_result(output_dir: Path, step_number: int, content: str, is_json: bool = False) -> None:
    """
    Single responsibility: Save intermediate step results for debugging
    Based on PRD section 8.3 - intermediate files requirement
    """
    intermediates_dir = output_dir / "intermediates"
    
    if step_number == 1:
        filename = "step1_analysis.txt"
    elif step_number == 2:
        filename = "step2_profile.json"
    else:
        return  # Only save Step 1 and Step 2 intermediates as specified
    
    file_path = intermediates_dir / filename
    
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            if is_json and isinstance(content, (dict, list)):
                json.dump(content, f, indent=2, ensure_ascii=False)
            else:
                f.write(content)
        
        print(f"Saved intermediate result: {file_path}")
        
    except Exception as e:
        print(f"Warning: Could not save intermediate result {filename}: {e}")


def save_formatted_prompt(output_dir: Path, step_number: int, prompt_content: str) -> None:
    """
    Single responsibility: Save formatted prompts for debugging and transparency
    Based on PRD section 8.3 - Save prompts sent to LLM for debugging
    """
    prompts_dir = output_dir / "prompts"
    
    if step_number == 1:
        filename = "step1_analysis_prompt.txt"
    elif step_number == 2:
        filename = "step2_profile_prompt.txt"
    elif step_number == 3:
        filename = "step3_proposal_prompt.txt"
    else:
        return  # Only save prompts for defined steps
    
    file_path = prompts_dir / filename
    
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(prompt_content)
        
        print(f"Saved formatted prompt: {file_path}")
        
    except Exception as e:
        print(f"Warning: Could not save prompt {filename}: {e}")


def save_final_output(output_dir: Path, 
                     step1_analysis: str,
                     step2_profile: Dict[str, Any], 
                     step3_proposal: Dict[str, Any]) -> str:
    """
    Single responsibility: Save final combined output JSON
    Based on PRD section 2.2 - System Output Format
    
    Creates final_output.json with combined format:
    {
        "insights": "Complete Step 1 analysis output as text",
        "profile": {Step 2 JSON output object},
        "proposal": {Step 3 JSON output object}
    }
    """
    final_output = {
        "insights": step1_analysis,
        "profile": step2_profile,
        "proposal": step3_proposal
    }
    
    output_file = output_dir / "final_output.json"
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=2, ensure_ascii=False)
        
        print(f"Saved final output: {output_file}")
        return str(output_file)
        
    except Exception as e:
        raise ValueError(f"Could not save final output: {e}")


def save_run_metadata(output_dir: Path, 
                     system_config: Dict[str, Any],
                     run_config: Dict[str, Any],
                     shared_state) -> None:
    """
    Single responsibility: Generate run metadata file
    Based on PRD section 8.3 - Run Metadata Contents
    """
    # Calculate processing times
    total_time = None
    if shared_state.processing_status.end_time and shared_state.processing_status.start_time:
        total_time = (shared_state.processing_status.end_time - 
                     shared_state.processing_status.start_time).total_seconds()
    
    metadata = {
        "run_id": shared_state.run_id,
        "processing_summary": {
            "total_processing_time_seconds": total_time,
            "start_time": shared_state.processing_status.start_time.isoformat() if shared_state.processing_status.start_time else None,
            "end_time": shared_state.processing_status.end_time.isoformat() if shared_state.processing_status.end_time else None,
            "completed_successfully": shared_state.processing_status.step3_completed
        },
        "retry_information": {
            "step1_retries": shared_state.retry_tracking.step1_retry_count,
            "step2_retries": shared_state.retry_tracking.step2_retry_count,
            "step3_retries": shared_state.retry_tracking.step3_retry_count,
            "total_retries": shared_state.retry_tracking.total_retry_count,
            "step1_errors": shared_state.retry_tracking.step1_errors,
            "step2_errors": shared_state.retry_tracking.step2_errors,
            "step3_errors": shared_state.retry_tracking.step3_errors
        },
        "configuration_used": {
            "system_config": system_config,
            "run_config": run_config
        },
        "input_files": {
            "quantitative_data": shared_state.input_files.quantitative_data_path,
            "qualitative_analysis": shared_state.input_files.qualitative_analysis_path
        }
    }
    
    metadata_file = output_dir / "run_metadata.json"
    
    try:
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"Saved run metadata: {metadata_file}")
        
    except Exception as e:
        print(f"Warning: Could not save run metadata: {e}")


def setup_logging(output_dir: Path, log_level: str = "INFO") -> None:
    """
    Single responsibility: Set up logging to run_log.txt file
    Simplicity first: Basic logging configuration
    """
    import logging
    
    log_file = output_dir / "run_log.txt"
    
    # Configure logging to both file and console
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    print(f"Logging configured - output will be saved to: {log_file}")


def read_text_file(file_path: str) -> str:
    """
    Single responsibility: Read text file with error handling
    Simplicity first: Basic file reading utility
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        raise ValueError(f"Cannot read text file {file_path}: {e}")


def read_json_file(file_path: str) -> Dict[str, Any]:
    """
    Single responsibility: Read JSON file with error handling
    Simplicity first: Basic JSON loading utility
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in file {file_path}: {e}")
    except Exception as e:
        raise ValueError(f"Cannot read JSON file {file_path}: {e}")


def get_file_size_mb(file_path: str) -> float:
    """
    Single responsibility: Get file size in MB for validation
    Minimal impact: Simple file size calculation
    """
    try:
        size_bytes = Path(file_path).stat().st_size
        return size_bytes / (1024 * 1024)  # Convert to MB
    except Exception as e:
        raise ValueError(f"Cannot get file size for {file_path}: {e}")