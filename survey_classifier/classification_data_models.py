from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


# =============================================================================
# SURVEY RESPONSE CLASSIFICATION MODELS
# =============================================================================

class ConfidenceScore(BaseModel):
    score: int = Field(ge=0, le=100, description="Confidence score from 0-100")
    rationale: str = Field(description="Detailed explanation for confidence level")


class CategoryAssignment(BaseModel):
    category: str = Field(description="Combined category in format 'tier1 - tier2'")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0.0-1.0")
    rationale: str = Field(description="Explanation for this category assignment")
    
    # These will be populated by post-processing
    tier1: Optional[str] = Field(default=None, description="Assigned tier1 category from taxonomy")
    tier2: Optional[str] = Field(default=None, description="Assigned tier2 category from taxonomy")


class SurveyClassificationResult(BaseModel):
    categories: List[CategoryAssignment] = Field(
        description="List of assigned categories with confidence scores"
    )
    needs_human_review: bool = Field(
        default=False, description="Whether this response needs human review"
    )
    review_reason: Optional[str] = Field(
        default=None, description="Specific reason if human review needed"
    )


class SurveyResponseTagging(BaseModel):
    classification: SurveyClassificationResult


# =============================================================================
# TAXONOMY GENERATION MODELS
# =============================================================================

class HierarchicalTaxonomyEntry(BaseModel):
    """Single entry in a hierarchical taxonomy"""
    tier1: str = Field(description="High-level category (Tier 1)")
    tier2: str = Field(description="Specific subcategory (Tier 2)")
    
    model_config = ConfigDict(extra="allow")


class SurveyTaxonomy(BaseModel):
    taxonomy: List[HierarchicalTaxonomyEntry] = Field(
        description="Survey response categories (hierarchical taxonomy with tier1/tier2)"
    )
    version: str = Field(default="1.0", description="Taxonomy version")
    created_from_sample_size: int = Field(
        default=0, description="Number of responses used to create this taxonomy"
    )
    
    def get_tier1_categories(self) -> List[str]:
        """Get unique tier1 categories"""
        return list(set(entry.tier1 for entry in self.taxonomy))
    
    def get_tier2_for_tier1(self, tier1: str) -> List[str]:
        """Get tier2 categories for a specific tier1 category"""
        return [entry.tier2 for entry in self.taxonomy if entry.tier1 == tier1]
    
    def get_flat_taxonomy(self) -> List[str]:
        """Get flat list of tier2 categories for backward compatibility"""
        return [entry.tier2 for entry in self.taxonomy]


# =============================================================================
# COMMON DATA STRUCTURES
# =============================================================================

class SurveyResponse(BaseModel):
    """Standard survey response format for the system"""
    response_id: str = Field(description="Unique identifier for the response")
    question_text: str = Field(description="The survey question that was asked")
    response_text: str = Field(description="The respondent's answer/response")
    source_column: str = Field(description="Source column this response came from (for backward compatibility)")
    stakeholder_type: str = Field(description="Type of stakeholder (admin, undergraduates, faculty, leadership)")
    
    model_config = ConfigDict(extra="allow")




class TaxonomyEntry(BaseModel):
    """Standard taxonomy entry format (hierarchical)"""
    tier1: str = Field(description="Tier1 category name")
    tier2: str = Field(description="Tier2 category name")
    
    # For backward compatibility
    @property
    def category(self) -> str:
        """Return tier2 category for backward compatibility"""
        return self.tier2
    
    model_config = ConfigDict(extra="allow")


class ProcessingMetrics(BaseModel):
    """Standard metrics format for processing operations"""
    total_responses: int = Field(description="Total number of responses processed")
    successful_classifications: int = Field(description="Number of successfully classified responses")
    human_review_needed: int = Field(default=0, description="Number of responses needing human review")
    errors: int = Field(description="Number of errors encountered")
    total_input_tokens: int = Field(description="Total input tokens used")
    total_output_tokens: int = Field(description="Total output tokens generated")
    total_tokens: int = Field(description="Total tokens (input + output)")
    total_cost_usd: float = Field(description="Total cost in USD")
    average_cost_per_response: float = Field(description="Average cost per response in USD")
    model: str = Field(description="Model used for processing")
    processing_time_seconds: float = Field(description="Total processing time in seconds")
    
    # Optional retry-related metrics
    total_retry_attempts: int = Field(default=0, description="Total retry attempts made")
    average_retries_per_response: float = Field(default=0.0, description="Average retries per response")
    
    
    model_config = ConfigDict(extra="allow")




# =============================================================================
# ORCHESTRATOR OPTIMIZATION MODELS
# =============================================================================

class ClassificationConfig(BaseModel):
    """Configuration for response classification operations"""
    question: str = Field(description="The survey question")
    taxonomy: List[HierarchicalTaxonomyEntry] = Field(description="List of hierarchical taxonomy entries")
    taxonomy_version: str = Field(default="1.0", description="Version of taxonomy")
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0, description="Minimum confidence threshold")
    model_name: Optional[str] = Field(default=None, description="Model to use for classification")
    max_retries: Optional[int] = Field(default=None, description="Maximum retry attempts")
    retry_delay: Optional[float] = Field(default=None, description="Delay between retries")
    
    def get_flat_taxonomy(self) -> List[str]:
        """Get flat list of tier2 categories for backward compatibility"""
        return [entry.tier2 for entry in self.taxonomy]
    
    model_config = ConfigDict(extra="allow")


class ClassificationResult(BaseModel):
    """Result from single response classification"""
    response_id: str = Field(description="Unique identifier for the response")
    response_text: str = Field(description="The classified response text")
    source_column: Optional[str] = Field(default=None, description="Source column from CSV")
    categories: List[CategoryAssignment] = Field(description="Classification results")
    needs_human_review: bool = Field(default=False, description="Whether human review is needed")
    taxonomy_updated: bool = Field(default=False, description="Whether taxonomy was updated")
    final_classification: Optional[str] = Field(default=None, description="Final category after validation")
    
    
    # Processing metadata
    model_used: str = Field(description="Model used for classification")
    retry_attempts: int = Field(default=0, description="Number of retry attempts")
    error: Optional[str] = Field(default=None, description="Error message if processing failed")
    
    model_config = ConfigDict(extra="allow")




class BatchProcessingMetrics(BaseModel):
    """Metrics for batch processing operations"""
    total_responses: int = Field(description="Total responses processed")
    successful_classifications: int = Field(description="Successfully classified responses")
    human_review_needed: int = Field(default=0, description="Responses needing human review")
    errors: int = Field(description="Number of errors encountered")
    
    # Cost breakdown
    total_cost_usd: float = Field(description="Total cost in USD")
    
    # Token usage
    total_tokens: int = Field(description="Total tokens used")
    
    # Performance metrics
    processing_time_seconds: float = Field(description="Processing time in seconds")
    average_cost_per_response: float = Field(description="Average cost per response")
    total_retry_attempts: int = Field(default=0, description="Total retry attempts")
    average_retries_per_response: float = Field(default=0.0, description="Average retries per response")
    
    # Final taxonomy state
    final_taxonomy: List[HierarchicalTaxonomyEntry] = Field(description="Final hierarchical taxonomy after evolution")
    final_taxonomy_version: str = Field(description="Final taxonomy version")
    
    model_config = ConfigDict(extra="allow")


class ValidationResult(BaseModel):
    """Standard validation result format"""
    valid: bool = Field(description="Whether validation passed")
    errors: List[str] = Field(default=[], description="List of validation errors")
    warnings: List[str] = Field(default=[], description="List of validation warnings")
    
    model_config = ConfigDict(extra="allow")


# =============================================================================
# CUSTOM EXCEPTIONS
# =============================================================================

class TaxonomyValidationError(Exception):
    """Raised when classification response contains invalid taxonomy categories"""
    pass


# =============================================================================
# STAKEHOLDER ANALYSIS MODELS
# =============================================================================

class SurveyMetadata(BaseModel):
    """Metadata for survey data"""
    survey_id: str = Field(description="Unique identifier for the survey")
    university_id: str = Field(description="University identifier")
    total_open_questions: int = Field(description="Total number of open questions")
    total_qualitative_responses: int = Field(description="Total number of qualitative responses")
    collection_period: Dict[str, str] = Field(description="Collection period with start_date and end_date")
    stakeholder_distribution: Dict[str, int] = Field(description="Distribution of responses by stakeholder type")
    questions_by_pillar: Dict[str, int] = Field(description="Number of questions by pillar/topic")
    
    model_config = ConfigDict(extra="allow")


class QuestionMetadata(BaseModel):
    """Metadata for individual survey questions"""
    question_id: str = Field(description="Original question identifier")
    original_question_id: str = Field(description="Original question ID from source")
    question_topic: str = Field(description="Main topic/pillar of the question")
    question_sub_topic: str = Field(description="Sub-topic of the question")
    question_text: str = Field(description="The actual question text")
    total_responses: int = Field(description="Total responses across all stakeholders")
    
    model_config = ConfigDict(extra="allow")


class StakeholderAnalysis(BaseModel):
    """Analysis results for a specific stakeholder group"""
    total_responses: int = Field(description="Total responses from this stakeholder group")
    tier1_summary: Dict[str, int] = Field(description="Count of responses by tier1 category")
    tier2_detailed: List[Dict[str, Any]] = Field(description="Detailed tier2 analysis with counts and percentages")
    
    model_config = ConfigDict(extra="allow")


class StakeholderClassificationSummary(BaseModel):
    """Complete classification summary with stakeholder breakdown"""
    metadata: SurveyMetadata = Field(description="Survey metadata")
    survey_questions: List[Dict[str, Any]] = Field(description="List of questions with stakeholder analysis")
    
    model_config = ConfigDict(extra="allow")