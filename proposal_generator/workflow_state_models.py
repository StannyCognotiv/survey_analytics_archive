"""
State management models for University AI Readiness Proposal Generation System
Single responsibility: Pure data models with validation for shared state
Based on PRD section 4.1 - Shared State Components
"""

import time
from datetime import datetime
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class InputFilePaths(BaseModel):
    """
    Single responsibility: Track input file locations
    Based on PRD section 4.1 - Input File Paths
    """
    survey_instrument_path: str = Field(..., description="Survey instrument file location")
    quantitative_data_path: str = Field(..., description="CSV data files (quantitative responses)")
    qualitative_analysis_path: str = Field(..., description="Qualitative analysis results (JSON format)")


class ProcessedContent(BaseModel):
    """
    Single responsibility: Store processed content loaded dynamically by modules
    Based on PRD section 4.1 - Processed Content
    """
    # Complete formatted survey data for Step 1 input
    complete_formatted_survey_data: Optional[str] = None
    
    # Module outputs and data flow
    step1_analysis_output: Optional[str] = None  # Complete text output from Step 1
    step2_profile_output: Optional[Dict[str, Any]] = None  # JSON output from Step 2
    step3_proposal_output: Optional[Dict[str, Any]] = None  # Final JSON output from Step 3


class RetryTracking(BaseModel):
    """
    Single responsibility: Track retry attempts and error information
    Based on PRD section 4.1 - System Tracking
    """
    step1_retry_count: int = Field(default=0, description="Analysis module retry attempts")
    step2_retry_count: int = Field(default=0, description="Profile module retry attempts") 
    step3_retry_count: int = Field(default=0, description="Proposal module retry attempts")
    total_retry_count: int = Field(default=0, description="Total retry counter across all steps")
    
    # Error logging with specific failure descriptions
    step1_errors: list[str] = Field(default_factory=list, description="Step 1 error messages")
    step2_errors: list[str] = Field(default_factory=list, description="Step 2 error messages")
    step3_errors: list[str] = Field(default_factory=list, description="Step 3 error messages")


class ProcessingStatus(BaseModel):
    """
    Single responsibility: Track processing status and timing
    Based on PRD section 4.1 - System Tracking
    """
    current_step: str = Field(default="initialization", description="Currently processing step")
    step1_completed: bool = Field(default=False, description="Analysis step completion status")
    step2_completed: bool = Field(default=False, description="Profile step completion status")
    step3_completed: bool = Field(default=False, description="Proposal step completion status")
    
    # Processing timing for run metadata
    start_time: datetime = Field(default_factory=datetime.now, description="Pipeline start time")
    step1_start_time: Optional[datetime] = None
    step1_end_time: Optional[datetime] = None
    step2_start_time: Optional[datetime] = None
    step2_end_time: Optional[datetime] = None
    step3_start_time: Optional[datetime] = None
    step3_end_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


class SharedState(BaseModel):
    """
    Single responsibility: Complete shared state across modules with retry logic
    Combines all state components for workflow management
    """
    # Core state components
    input_files: InputFilePaths
    processed_content: ProcessedContent = Field(default_factory=ProcessedContent)
    retry_tracking: RetryTracking = Field(default_factory=RetryTracking)
    processing_status: ProcessingStatus = Field(default_factory=ProcessingStatus)
    
    # Configuration and metadata
    system_config: Optional[Dict[str, Any]] = None
    run_config: Optional[Dict[str, Any]] = None
    run_id: str = Field(default_factory=lambda: f"analysis_{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}")
    output_dir: Optional[str] = None
    
    @property
    def step_timing(self):
        """
        Backward compatibility property: Access timing information via processing_status
        Used by tests and file processor to access timing data
        """
        return self.processing_status
    
    def can_retry_step(self, step_number: int, max_retries_per_step: int, max_total_retries: int) -> bool:
        """
        Single responsibility: Check if a step can be retried based on limits
        Based on PRD retry logic: maximum 3 attempts per module, 5 total across all steps
        """
        if step_number == 1:
            step_retries = self.retry_tracking.step1_retry_count
        elif step_number == 2:
            step_retries = self.retry_tracking.step2_retry_count
        elif step_number == 3:
            step_retries = self.retry_tracking.step3_retry_count
        else:
            return False
        
        return (step_retries < max_retries_per_step and 
                self.retry_tracking.total_retry_count < max_total_retries)
    
    def record_step_attempt(self, step_number: int, error_message: Optional[str] = None) -> None:
        """
        Single responsibility: Record retry attempt and error for a step
        Minimal impact: Only updates retry counters and error logs
        """
        # Increment appropriate step retry counter
        if step_number == 1:
            self.retry_tracking.step1_retry_count += 1
            if error_message:
                self.retry_tracking.step1_errors.append(error_message)
        elif step_number == 2:
            self.retry_tracking.step2_retry_count += 1
            if error_message:
                self.retry_tracking.step2_errors.append(error_message)
        elif step_number == 3:
            self.retry_tracking.step3_retry_count += 1
            if error_message:
                self.retry_tracking.step3_errors.append(error_message)
        
        # Increment total retry counter
        self.retry_tracking.total_retry_count += 1
    
    def set_step_timing(self, step_number: int, start: bool = True) -> None:
        """
        Single responsibility: Record step timing for metadata generation
        Simplicity first: Basic timestamp recording
        """
        current_time = datetime.now()
        
        if step_number == 1:
            if start:
                self.processing_status.step1_start_time = current_time
                self.processing_status.current_step = "step1_analysis"
            else:
                self.processing_status.step1_end_time = current_time
                self.processing_status.step1_completed = True
        elif step_number == 2:
            if start:
                self.processing_status.step2_start_time = current_time
                self.processing_status.current_step = "step2_profile"
            else:
                self.processing_status.step2_end_time = current_time
                self.processing_status.step2_completed = True
        elif step_number == 3:
            if start:
                self.processing_status.step3_start_time = current_time
                self.processing_status.current_step = "step3_proposal"
            else:
                self.processing_status.step3_end_time = current_time
                self.processing_status.step3_completed = True
                self.processing_status.end_time = current_time
                self.processing_status.current_step = "completed"