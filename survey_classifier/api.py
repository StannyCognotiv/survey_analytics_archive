#!/usr/bin/env python3
"""
Survey Classifier API
Provides programmatic interface for survey classification functionality
"""

import os
import sys
import time
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

from .survey_orchestrator import orchestrator
from .survey_file_operations import (
    ensure_directory_exists,
    load_survey_responses,
    save_classification_summary,
    save_comprehensive_json_collection
)
from .survey_config_manager import config_manager


def load_system_config() -> Dict[str, Any]:
    """Load system configuration"""
    return config_manager.load_system_config()


def setup_environment() -> bool:
    """Setup environment variables - simplified approach matching proposal generator"""
    load_dotenv()  # Search up directory tree for .env file
    
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not found in environment variables.")
        print("Please set your OpenAI API key in .env file or environment variable.")
        return False
    return True


def create_console_progress_callback():
    """Create a progress callback for console output - copied from main.py"""
    def console_progress_callback(completed, total, current_result, current_response, cumulative_cost, errors, rate):
        """Progress callback for console display"""
        progress_pct = completed / total
        
        # Create progress bar
        bar_length = 40
        filled_length = int(bar_length * progress_pct)
        bar = '█' * filled_length + '░' * (bar_length - filled_length)
        
        # Display progress with metrics
        print(f"\r🔄 Progress: [{bar}] {completed}/{total} ({progress_pct:.1%}) | "
              f"💰${cumulative_cost:.4f} | ❌{errors} errors | ⚡{rate:.1f} items/s", end='', flush=True)
        
        # Print newline when complete
        if completed == total:
            print()  # Add newline after progress bar completion
    
    return console_progress_callback


def run_survey_classification(
    input_json_path: str,
    output_dir: str,
    config_overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Run survey classification with existing orchestrator
    
    Args:
        input_json_path: Path to extracted qualitative data JSON
        output_dir: Directory for classification outputs
        config_overrides: Optional config parameter overrides
    
    Returns:
        dict: Classification results and metadata
        {
            "success": True,
            "output_files": {
                "classification_summary": "path/to/classification_summary.json",
                "taxonomy_results": "path/to/taxonomy_results.json"
            },
            "metadata": {
                "total_responses": 150,
                "cost_usd": 1.23,
                "duration_seconds": 456.7,
                "questions_processed": 9
            }
        }
    """
    start_time = time.time()
    
    try:
        # Setup environment
        if not setup_environment():
            return {
                "success": False,
                "error_message": "Environment setup failed - missing OPENAI_API_KEY"
            }
        
        # Create base configuration for full-pipeline mode
        base_config = {
            'mode': 'full-pipeline',
            'input_files': {
                'responses_json': input_json_path
            },
            'settings': {
                'sample_size': 100,
                'confidence_threshold': 0.7,
                'max_categories_per_response': 3
            },
            'debug': {
                'enabled': False,
                'max_responses_per_stakeholder': None,
                'max_questions': None,
                'stakeholder_filter': [],
                'random_seed': None
            },
            'output': {
                'output_dir': output_dir,
                'taxonomy_log': 'taxonomy_results.json',
                'summary': 'classification_summary.json',
                'timestamp_files': False,
                'save_intermediate': True
            },
            'progressive_save': {
                'enabled': True
            }
        }
        
        # Apply config overrides if provided
        if config_overrides:
            # Deep merge config overrides
            for key, value in config_overrides.items():
                if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
                    base_config[key].update(value)
                else:
                    base_config[key] = value
        
        print("🚀 Starting Survey Classification API")
        print(f"📁 JSON file: {input_json_path}")
        
        # Load survey questions from JSON to display
        try:
            survey_responses = load_survey_responses(input_json_path)
            print(f"📊 Survey questions: {len(survey_responses)}")
            
            # Display questions
            for i, question in enumerate(survey_responses.keys(), 1):
                print(f"  {i}. {question[:60]}...")
        except Exception as e:
            print(f"Warning: Could not preview questions: {e}")
        
        # Create unified output directory
        ensure_directory_exists(output_dir)
        
        # Create progress callback for console
        progress_callback = create_console_progress_callback()
        
        # Extract debug configuration
        debug_config = base_config.get('debug', {})
        
        # Use orchestrator for full survey pipeline
        print(f"\n🔄 Processing surveys with adaptive taxonomy...")
        print(f"📏 Sample size: {base_config['settings']['sample_size']}")
        print(f"🎯 Confidence threshold: {base_config['settings']['confidence_threshold']}")
        print(f"📁 Output directory: {output_dir}")
        
        # Setup progressive saving configuration
        progressive_save_config = {
            'enabled': True,
            'output_dir': output_dir
        }
        print(f"💾 Progressive saving enabled - results will be saved after each question")
        
        # Execute the classification pipeline
        results = orchestrator.workflow_full_pipeline(
            json_path=input_json_path,
            sample_size=base_config['settings']['sample_size'],
            confidence_threshold=base_config['settings']['confidence_threshold'],
            progress_callback=progress_callback,
            progressive_save_config=progressive_save_config,
            debug_config=debug_config
        )
        
        # Display summary
        metrics = results['aggregate_metrics']
        print(f"\n📊 Summary:")
        print(f"  📈 Total surveys processed: {metrics['total_surveys']}")
        print(f"  📝 Total responses: {metrics['total_responses']}")
        print(f"  💰 Total cost: ${metrics['total_cost_usd']:.4f}")
        print(f"  ⏱️  Processing time: {metrics['total_processing_time']:.1f}s")
        
        # Generate output file paths
        classification_summary_path = os.path.join(output_dir, base_config['output']['summary'])
        taxonomy_results_path = os.path.join(output_dir, base_config['output']['taxonomy_log'])
        
        # Save comprehensive results
        save_classification_summary(results['classification_results'], classification_summary_path, json_input_path=input_json_path)
        
        # Save comprehensive JSON collection with all results
        comprehensive_results_path = os.path.join(output_dir, "results_collection.json")
        save_comprehensive_json_collection(results, base_config, comprehensive_results_path)
        
        duration = time.time() - start_time
        
        print("\n🎉 Survey classification completed successfully!")
        
        return {
            "success": True,
            "output_files": {
                "classification_summary": classification_summary_path,
                "taxonomy_results": taxonomy_results_path
            },
            "metadata": {
                "total_responses": metrics['total_responses'],
                "cost_usd": metrics['total_cost_usd'],
                "duration_seconds": round(duration, 2),
                "questions_processed": metrics['total_surveys']
            }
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
        
    except Exception as e:
        error_msg = f"Survey classification error: {str(e)}"
        print(f"\n❌ {error_msg}")
        return {
            "success": False,
            "error_message": error_msg,
            "metadata": {
                "duration_seconds": round(time.time() - start_time, 2)
            }
        }


if __name__ == "__main__":
    # Test the API with sample data
    test_result = run_survey_classification(
        input_json_path="static/inputs/vietnam_qualitative_responses_data.json",
        output_dir="static/outputs/api_test",
        config_overrides={
            'debug': {'enabled': True, 'max_responses_per_stakeholder': 2}
        }
    )
    print(f"\nAPI Test Result: {test_result}")