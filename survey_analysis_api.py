#!/usr/bin/env python3
"""
Survey Analysis API Server
Simple Flask API wrapper for the integrated survey analysis pipeline.

Usage:
    python survey_analysis_api.py

API Endpoint:
    POST /analyze - Accepts survey JSON data and returns final analysis
"""

import os
import json
import tempfile
from typing import Dict, Any
from flask import Flask, request, jsonify
from run_integrated_pipeline import run_integrated_pipeline

app = Flask(__name__)

@app.route('/analyze', methods=['POST'])
def analyze_survey():
    """
    Analyze survey data and return final insights and profile.
    
    Expects JSON payload with same structure as vietnam_responses_survey_data.json
    Returns the final analysis (insights + profile) from the pipeline.
    """
    try:
        # Get JSON data from request
        survey_data = request.get_json()
        
        if not survey_data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        # Create temporary file for survey data
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
            json.dump(survey_data, temp_file, indent=2, ensure_ascii=False)
            temp_file_path = temp_file.name
        
        try:
            # Run the integrated pipeline
            pipeline_result = run_integrated_pipeline(
                raw_survey_path=temp_file_path,
                output_base_dir=tempfile.gettempdir()
            )
            
            # Check if pipeline was successful
            if not pipeline_result.get("success", False):
                error_msg = pipeline_result.get("error_message", "Pipeline execution failed")
                return jsonify({"error": error_msg}), 500
            
            # Get the final analysis file path
            final_analysis_path = pipeline_result.get("final_outputs", {}).get("final_analysis", "")
            
            if not final_analysis_path or not os.path.exists(final_analysis_path):
                return jsonify({"error": "Final analysis file not found"}), 500
            
            # Read and return the final analysis
            with open(final_analysis_path, 'r', encoding='utf-8') as f:
                final_analysis = json.load(f)
            
            return jsonify(final_analysis)
            
        finally:
            # Clean up temporary input file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
        
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Simple health check endpoint."""
    return jsonify({"status": "healthy", "service": "Survey Analysis API"})


if __name__ == '__main__':
    print("Starting Survey Analysis API Server")
    print("POST to /analyze with survey JSON data")
    print("GET /health for health check")
    print("-" * 50)
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)