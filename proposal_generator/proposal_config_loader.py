"""
Configuration loader for University AI Readiness Proposal Generation System
Single responsibility: Load and validate system and run configurations
Based on PRD sections 7.3 and 8.4
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def load_system_config() -> Dict[str, Any]:
    """
    Single responsibility: Load system configuration with environment variable support
    Simplicity first: Basic YAML loading with fallback to default path
    
    Environment variable: SYSTEM_CONFIG_PATH -> src/config/system_config.yaml (fallback)
    """
    # Get system config path from environment variable or use default
    config_path = os.getenv('SYSTEM_CONFIG_PATH', 'proposal_generator/config/system_config.yaml')
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"System configuration file not found: {config_file}")
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Basic validation that required sections exist
        required_sections = ['llm_settings', 'retry_settings', 'validation_settings']
        for section in required_sections:
            if section not in config:
                raise ValueError(f"Missing required section in system config: {section}")
        
        return config
        
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in system configuration: {e}")


def load_run_config(run_config_path: str) -> Dict[str, Any]:
    """
    Single responsibility: Load run configuration for specific execution
    Simplicity first: Basic YAML loading with path validation
    """
    config_file = Path(run_config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Run configuration file not found: {config_file}")
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Basic validation that required sections exist
        if 'input_files' not in config:
            raise ValueError("Missing required section in run config: input_files")
        
        # Validate that input file paths are specified
        input_files = config['input_files']
        required_inputs = ['quantitative_data_path']
        optional_inputs = ['qualitative_analysis_path']
        
        for input_key in required_inputs:
            if input_key not in input_files or not input_files[input_key]:
                raise ValueError(f"Missing required input file path: {input_key}")
        
        # Optional inputs can be None
        for input_key in optional_inputs:
            if input_key not in input_files:
                input_files[input_key] = None
        
        return config
        
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in run configuration: {e}")


def validate_environment_variables() -> None:
    """
    Single responsibility: Validate required environment variables
    Based on PRD section 8.4 - Environment Configuration
    """
    # Check for required OpenAI API key
    openai_api_key = os.getenv('OPENAI_API_KEY')
    if not openai_api_key:
        raise ValueError(
            "Missing required environment variable: OPENAI_API_KEY\n"
            "Please set your OpenAI API key: export OPENAI_API_KEY=your_key_here"
        )
    
    # SYSTEM_CONFIG_PATH is optional (has fallback), so no validation needed
    
    print("Environment variables validated successfully")


def validate_input_files(run_config: Dict[str, Any]) -> None:
    """
    Single responsibility: Validate that input files exist and are readable
    Minimal impact: Only checks file existence, no content validation
    """
    input_files = run_config['input_files']
    
    for file_key, file_path in input_files.items():
        # Skip validation for qualitative_analysis_path if it's None (quantitative-only mode)
        if file_key == 'qualitative_analysis_path' and file_path is None:
            continue
            
        file_path_obj = Path(file_path)
        
        if not file_path_obj.exists():
            raise FileNotFoundError(f"Input file not found: {file_key} -> {file_path}")
        
        if not file_path_obj.is_file():
            raise ValueError(f"Path is not a file: {file_key} -> {file_path}")
        
        # Basic readability check
        try:
            with open(file_path_obj, 'r', encoding='utf-8') as f:
                f.read(1)  # Read just one character to test readability
        except Exception as e:
            raise ValueError(f"Cannot read input file: {file_key} -> {file_path}: {e}")
    
    print("Input files validation completed successfully")