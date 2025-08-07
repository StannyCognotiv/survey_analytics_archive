import json
import logging
import os
import tempfile
import requests
import uvicorn
from app_types.requests import AnalyzeRequest
from fastapi import FastAPI, HTTPException, BackgroundTasks
from run_integrated_pipeline import run_integrated_pipeline

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = FastAPI()


def send_to_webhook(webhook_url: str, recommendation_id: str, result: dict):
    logger.info(f"Sending {recommendation_id} to {webhook_url}")
    payload = {
        "type": "AI_RECOMMENDATION.COMPLETED",
        "data": {
            "recommendation_id": recommendation_id,
            "result": result,
        }
    }

    try:
        requests.post(webhook_url, json=payload, verify=False)
    except Exception as e:
        logger.error(f"Failed to send to webhook: {e}")

@app.post("/analyze")
def analyze_survey(request_data: AnalyzeRequest, background_tasks: BackgroundTasks):
    logger.info(f"Analyze survey request received. Metadata: {request_data.batch_metadata}")

    try:
        # Create temporary file for survey data
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
            json.dump(request_data.model_dump(), temp_file, indent=2, ensure_ascii=False)
            temp_file_path = temp_file.name

    except Exception as e:
        raise HTTPException(status_code=400, detail=f'Internal server error: {str(e)}')

    logger.debug(f"Temp file path: {temp_file_path}")

    def process_and_send():
        try:
            # Run the integrated pipeline
            pipeline_result = run_integrated_pipeline(
                raw_survey_path=temp_file_path,
                output_base_dir=tempfile.gettempdir()
            )

            # Check if pipeline was successful
            if not pipeline_result.get("success", False):
                error_msg = pipeline_result.get("error_message", "Pipeline execution failed")
                raise HTTPException(status_code=500, detail=error_msg)

            # Get the final analysis file path
            final_analysis_path = pipeline_result.get("final_outputs", {}).get("final_analysis", "")

            if not final_analysis_path or not os.path.exists(final_analysis_path):
                raise HTTPException(status_code=500, detail="Final analysis file not found")

            # Read and return the final analysis
            with open(final_analysis_path, 'r', encoding='utf-8') as f:
                final_analysis = json.load(f)

                send_to_webhook(
                    webhook_url=request_data.webhook_url,
                    recommendation_id=request_data.batch_metadata.survey_id,
                    result=final_analysis,
                )
        except Exception as e:
            logger.error(f"Error processing survey data: {str(e)}")

    background_tasks.add_task(process_and_send)

    return {
        "status": "OK",
        "message": "Payload stored and processing started"
    }

@app.get("/health")
def health_check():
    logger.info("Health check called")

    return {
        "status": "OK",
        "message": "Server is alive!",
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8006)
