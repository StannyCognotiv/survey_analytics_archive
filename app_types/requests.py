from pydantic import BaseModel
from typing import List, Literal


class AnalyzeRequest(BaseModel):
    class BatchMetadata(BaseModel):
        class CollectionPeriod(BaseModel):
            start_date: str
            end_date: str

        survey_id: str
        university_id: str
        extraction_timestamp: str
        total_responses: int
        collection_period: CollectionPeriod

    class Response(BaseModel):
        class RespondentProfile(BaseModel):
            profile_id: str
            stakeholder_group: str

        class SurveyResponse(BaseModel):
            question_id: str
            question_topic: str
            question_sub_topic: str
            question_text: str
            question_type: Literal["likert_scale", "multiple_choice", "open_text"]
            user_choice: str | int
            scale_range: str | None = None
            options: List[str] | None = None

        respondent_profile: RespondentProfile
        survey_responses: List[SurveyResponse]

    webhook_url: str
    batch_metadata: BatchMetadata
    responses: List[Response]
