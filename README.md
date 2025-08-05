# Full Survey Analytics Pipeline

AI-powered survey analysis system that processes raw survey data through classification and generates insights.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the integrated pipeline:
   ```bash
   python run_integrated_pipeline.py
   ```

3. Start API server:
   ```bash
   python survey_analysis_api.py
   ```

## Components

- **Survey Classifier**: Processes and classifies survey responses
- **Proposal Generator**: Generates insights and analysis from classified data
- **API Server**: Flask API wrapper for the pipeline

## Requirements

- Python 3.x
- Dependencies listed in `requirements.txt`