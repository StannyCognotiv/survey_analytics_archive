#!/usr/bin/env python3
"""
Integrated Survey Analysis Pipeline
Main orchestrator script that executes the complete pipeline:
Raw Survey Data → Qualitative Extraction → Classification → Proposal Generation → Final Insights

Usage:
    python run_integrated_pipeline.py
    python run_integrated_pipeline.py --input custom_survey.json
    python run_integrated_pipeline.py --output-dir custom_outputs/
"""

import os
import sys
import time
import yaml
import json
import argparse
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv
from collections import defaultdict

# Load environment variables early for the entire pipeline
load_dotenv()

# Clean, simple imports - no more importlib hacks!
from survey_classifier import run_survey_classification
from proposal_generator import run_proposal_generation
from proposal_generator.qualitative_data_extractor import extract_qualitative_data


def detect_open_text_questions(survey_data_path: str) -> Dict[str, Any]:
    """
    Detect presence of open-text questions in survey data
    
    Returns:
        {
            "has_open_text_questions": bool,
            "open_text_count": int,
            "total_unique_questions": int,
            "question_type_distribution": {"likert_scale": 45, "multiple_choice": 3, "open_text": 0}
        }
    """
    try:
        with open(survey_data_path, 'r', encoding='utf-8') as f:
            survey_data = json.load(f)
        
        # Count unique questions by question_id and question_type
        unique_questions = set()
        for response in survey_data.get('responses', []):
            for question in response.get('survey_responses', []):
                question_id = question.get('question_id', '')
                question_type = question.get('question_type', '')
                unique_questions.add((question_id, question_type))
        
        # Analyze question type distribution
        question_type_distribution = defaultdict(int)
        open_text_count = 0
        for question_id, question_type in unique_questions:
            question_type_distribution[question_type] += 1
            if question_type == 'open_text':
                open_text_count += 1
        
        return {
            "has_open_text_questions": open_text_count > 0,
            "open_text_count": open_text_count,
            "total_unique_questions": len(unique_questions),
            "question_type_distribution": dict(question_type_distribution)
        }
    except Exception as e:
        print(f"❌ Error detecting question types: {e}")
        return {
            "has_open_text_questions": False,
            "open_text_count": 0,
            "total_unique_questions": 0,
            "question_type_distribution": {},
            "error": str(e)
        }


def load_pipeline_config(config_path: str = "pipeline_run_config.yaml") -> Dict[str, Any]:
    """Load pipeline configuration from YAML file"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"❌ Pipeline configuration file '{config_path}' not found.")
        print("Please ensure pipeline_run_config.yaml exists in the project root.")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"❌ Error parsing pipeline configuration file: {e}")
        sys.exit(1)


def create_timestamped_output_directory(base_dir: str) -> str:
    """Create timestamped output directory"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Create subdirectories for organized output
    os.makedirs(os.path.join(output_dir, "extracted_data"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "classification_results"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "proposal_analysis"), exist_ok=True)
    
    return output_dir


def save_pipeline_metadata(output_dir: str, pipeline_results: Dict[str, Any], total_duration: float):
    """Save comprehensive pipeline metadata"""
    metadata = {
        "pipeline_info": {
            "version": "1.0",
            "execution_time": datetime.now().isoformat(),
            "total_duration_seconds": round(total_duration, 2),
            "input_file": pipeline_results.get("input_file", ""),
            "output_directory": output_dir
        },
        "step_durations": {
            "qualitative_extraction": pipeline_results.get("step_results", {}).get("extraction", {}).get("metadata", {}).get("duration_seconds", 0),
            "survey_classification": pipeline_results.get("step_results", {}).get("classification", {}).get("metadata", {}).get("duration_seconds", 0),
            "proposal_generation": pipeline_results.get("step_results", {}).get("proposal_generation", {}).get("metadata", {}).get("duration_seconds", 0)
        },
        "data_metrics": {
            "total_responses": pipeline_results.get("step_results", {}).get("classification", {}).get("metadata", {}).get("total_responses", 0),
            "qualitative_responses": pipeline_results.get("step_results", {}).get("extraction", {}).get("metadata", {}).get("total_responses", 0),
            "questions_processed": pipeline_results.get("step_results", {}).get("extraction", {}).get("metadata", {}).get("questions_processed", 0)
        },
        "cost_summary": {
            "total_cost_usd": pipeline_results.get("step_results", {}).get("classification", {}).get("metadata", {}).get("cost_usd", 0) + 
                            pipeline_results.get("step_results", {}).get("proposal_generation", {}).get("metadata", {}).get("cost_usd", 0),
            "classification_cost": pipeline_results.get("step_results", {}).get("classification", {}).get("metadata", {}).get("cost_usd", 0),
            "proposal_cost": pipeline_results.get("step_results", {}).get("proposal_generation", {}).get("metadata", {}).get("cost_usd", 0)
        },
        "success_metrics": {
            "pipeline_success": pipeline_results.get("success", False),
            "steps_completed": pipeline_results.get("steps_completed", 0),
            "errors_encountered": len([step for step in pipeline_results.get("step_results", {}).values() if not step.get("success", True)])
        }
    }
    
    metadata_path = os.path.join(output_dir, "pipeline_metadata.json")
    import json
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    return metadata_path


def run_integrated_pipeline(
    raw_survey_path: Optional[str] = None,
    output_base_dir: str = "outputs",
    config_path: str = "pipeline_run_config.yaml"
) -> Dict[str, Any]:
    """
    Execute complete integrated survey analysis pipeline
    
    Args:
        raw_survey_path: Path to raw survey JSON file
        output_base_dir: Base directory for outputs (timestamped subfolder created)
        config_path: Path to pipeline configuration file
    
    Returns:
        dict: Complete pipeline results with metadata
    """
    start_time = time.time()
    
    print("Integrated Survey Analysis Pipeline")
    print("=" * 60)
    
    try:
        # Load pipeline configuration
        print("Loading pipeline configuration...")
        config = load_pipeline_config(config_path)
        
        # Use provided path or fall back to config
        if raw_survey_path is None:
            raw_survey_path = config['input_settings']['raw_survey_data_path']
        
        print(f"📁 Input file: {raw_survey_path}")
        
        # Validate input file exists
        if not os.path.exists(raw_survey_path):
            raise FileNotFoundError(f"Input survey file not found: {raw_survey_path}")
        
        # Create timestamped output directory
        output_dir = create_timestamped_output_directory(output_base_dir)
        print(f"📁 Output directory: {output_dir}")
        
        # Initialize results tracking
        pipeline_results = {
            "success": False,
            "input_file": raw_survey_path,
            "pipeline_metadata": {},
            "step_results": {},
            "final_outputs": {},
            "steps_completed": 0
        }
        
        # Add question type detection before Step 1
        print("🔍 Analyzing survey question types...")
        question_analysis = detect_open_text_questions(raw_survey_path)
        print(f"   - Total unique questions: {question_analysis['total_unique_questions']}")
        print(f"   - Open-text questions: {question_analysis['open_text_count']}")
        print(f"   - Question types: {question_analysis['question_type_distribution']}")

        has_open_text = question_analysis["has_open_text_questions"]

        if has_open_text:
            # Original 3-step pipeline for surveys with open-text questions
            print("\n📝 Survey contains open-text questions - executing full pipeline")
            
            print("\n" + "=" * 60)
            print("STEP 1: Qualitative Data Extraction")
            print("=" * 60)
            
            # Step 1: Extract qualitative data
            extracted_data_path = os.path.join(output_dir, "extracted_data", "qualitative_data.json")
            extraction_result = extract_qualitative_data(raw_survey_path, extracted_data_path)
            
            if not extraction_result.get("success", False):
                pipeline_results["step_results"]["extraction"] = extraction_result
                pipeline_results["error_message"] = f"Step 1 failed: {extraction_result.get('error_message', 'Unknown error')}"
                return pipeline_results
            
            pipeline_results["step_results"]["extraction"] = extraction_result
            pipeline_results["steps_completed"] += 1
            print(f"✅ Step 1 completed successfully!")
            
            print("\n" + "=" * 60)
            print("STEP 2: Survey Classification")
            print("=" * 60)
            
            # Step 2: Run survey classification
            classification_output_dir = os.path.join(output_dir, "classification_results")
            classification_config_overrides = config.get('survey_classification', {})
            
            classification_result = run_survey_classification(
                input_json_path=extracted_data_path,
                output_dir=classification_output_dir,
                config_overrides=classification_config_overrides
            )
            
            if not classification_result.get("success", False):
                pipeline_results["step_results"]["classification"] = classification_result
                pipeline_results["error_message"] = f"Step 2 failed: {classification_result.get('error_message', 'Unknown error')}"
                return pipeline_results
            
            pipeline_results["step_results"]["classification"] = classification_result
            pipeline_results["steps_completed"] += 1
            print(f"✅ Step 2 completed successfully!")
            
            print("\n" + "=" * 60)
            print("STEP 3: Proposal Generation")
            print("=" * 60)
            
            # Step 3: Run proposal generation
            proposal_output_dir = os.path.join(output_dir, "proposal_analysis")
            classification_summary_path = classification_result.get("output_files", {}).get("classification_summary", "")
            proposal_config_overrides = config.get('proposal_generation', {})
            
            proposal_result = run_proposal_generation(
                quantitative_data_path=raw_survey_path,
                classification_summary_path=classification_summary_path,
                output_dir=proposal_output_dir,
                config_overrides=proposal_config_overrides
            )
            
            if not proposal_result.get("success", False):
                pipeline_results["step_results"]["proposal_generation"] = proposal_result
                pipeline_results["error_message"] = f"Step 3 failed: {proposal_result.get('error_message', 'Unknown error')}"
                return pipeline_results
            
            pipeline_results["step_results"]["proposal_generation"] = proposal_result
            pipeline_results["steps_completed"] += 1
            print(f"✅ Step 3 completed successfully!")
            
            # Collect final output paths for full pipeline
            pipeline_results["final_outputs"] = {
                "extracted_data": extracted_data_path,
                "classification_summary": classification_summary_path,
                "final_analysis": proposal_result.get("final_output", "")
            }
            
        else:
            # Quantitative-only pipeline
            print("\n📊 Survey contains only quantitative questions - executing quantitative-only pipeline")
            
            print("\n" + "=" * 60)
            print("STEP 1: Quantitative-Only Proposal Generation")
            print("=" * 60)
            
            # Skip qualitative extraction and classification, go directly to proposal generation
            proposal_output_dir = os.path.join(output_dir, "proposal_analysis")
            proposal_config_overrides = config.get('proposal_generation', {})
            
            proposal_result = run_proposal_generation(
                quantitative_data_path=raw_survey_path,
                classification_summary_path=None,  # No classification data available
                output_dir=proposal_output_dir,
                config_overrides=proposal_config_overrides
            )
            
            if not proposal_result.get("success", False):
                pipeline_results["step_results"]["proposal_generation"] = proposal_result
                pipeline_results["error_message"] = f"Quantitative analysis failed: {proposal_result.get('error_message', 'Unknown error')}"
                return pipeline_results
            
            pipeline_results["step_results"]["proposal_generation"] = proposal_result
            pipeline_results["steps_completed"] += 1
            
            # Collect final output paths for quantitative-only pipeline
            pipeline_results["final_outputs"] = {
                "extracted_data": "N/A - Quantitative only",
                "classification_summary": "N/A - Quantitative only", 
                "final_analysis": proposal_result.get("final_output", "")
            }
            print(f"✅ Quantitative-only analysis completed successfully!")
        
        # Mark pipeline as successful
        pipeline_results["success"] = True
        
        # Add question analysis to pipeline metadata
        pipeline_results["question_analysis"] = question_analysis
        
        # Save pipeline metadata
        total_duration = time.time() - start_time
        metadata_path = save_pipeline_metadata(output_dir, pipeline_results, total_duration)
        
        # Final success summary
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Output directory: {output_dir}")
        print(f"Final analysis: {pipeline_results['final_outputs']['final_analysis']}")
        print(f"Pipeline metadata: {metadata_path}")
        print(f"Total duration: {total_duration:.1f} seconds")
        
        # Display cost summary if available
        cost_summary = pipeline_results.get("step_results", {}).get("classification", {}).get("metadata", {}).get("cost_usd", 0)
        if cost_summary > 0:
            print(f"Total cost: ${cost_summary:.4f}")
        
        pipeline_results["pipeline_metadata"]["total_duration"] = total_duration
        pipeline_results["pipeline_metadata"]["output_directory"] = output_dir
        
        return pipeline_results
        
    except Exception as e:
        error_msg = f"Pipeline execution error: {str(e)}"
        print(f"\n❌ {error_msg}")
        
        pipeline_results["success"] = False
        pipeline_results["error_message"] = error_msg
        pipeline_results["pipeline_metadata"]["total_duration"] = time.time() - start_time
        
        return pipeline_results


def main():
    """Command-line interface for the integrated pipeline"""
    parser = argparse.ArgumentParser(
        description="Integrated Survey Analysis Pipeline",
        epilog="Example: python run_integrated_pipeline.py --input survey.json --output-dir results/"
    )
    parser.add_argument(
        "--input",
        help="Path to raw survey JSON file (overrides config file)"
    )
    parser.add_argument(
        "--output-dir",
        default="static/outputs",
        help="Base output directory (default: static/outputs)"
    )
    parser.add_argument(
        "--config",
        default="pipeline_run_config.yaml",
        help="Path to pipeline configuration file (default: pipeline_run_config.yaml)"
    )
    
    args = parser.parse_args()
    
    # Execute pipeline
    result = run_integrated_pipeline(
        raw_survey_path=args.input,
        output_base_dir=args.output_dir,
        config_path=args.config
    )
    
    # Exit with appropriate code
    if result.get("success", False):
        print("\n✅ Pipeline execution completed successfully")
        sys.exit(0)
    else:
        print(f"\n❌ Pipeline execution failed: {result.get('error_message', 'Unknown error')}")
        sys.exit(1)


if __name__ == "__main__":
    main()