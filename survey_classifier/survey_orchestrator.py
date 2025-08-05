"""
Survey Classifier System - Core Orchestrator (Simplified)

This module provides high-level orchestration functions for taxonomy generation
and response classification without validation or taxonomy evolution.
"""

import time
from typing import Dict, Any, List, Tuple, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from .taxonomy_generator import SurveyTaxonomyGenerator
from .response_classifier import SurveyResponseClassifier
from .survey_config_manager import config_manager
from .survey_file_operations import load_survey_responses, load_survey_metadata, save_classification_summary, save_cost_summary, save_detailed_cost_breakdown, save_progressive_results
from .classification_data_models import ClassificationConfig, ClassificationResult, BatchProcessingMetrics, HierarchicalTaxonomyEntry, CategoryAssignment
from .analysis_report_generator import AnalysisReportGenerator


class ProgressTracker:
    """Helper class to track and report progress during batch processing"""
    
    def __init__(self, total_items: int):
        self.total_items = total_items
        self.completed = 0
        self.errors = 0
        self.cumulative_cost = 0.0
        self.start_time = time.time()
    
    def update(self, result: ClassificationResult, cost: float):
        """Update progress with a new result"""
        self.completed += 1
        self.cumulative_cost += cost
        
        if result.error:
            self.errors += 1
    
    def get_rate(self) -> float:
        """Calculate processing rate (items per second)"""
        elapsed = time.time() - self.start_time
        return self.completed / elapsed if elapsed > 0 else 0.0
    
    def call_progress_callback(self, callback: Optional[Callable], current_result: ClassificationResult, current_item: Any):
        """Call progress callback if provided"""
        if callback:
            callback(
                completed=self.completed,
                total=self.total_items,
                current_result=current_result,
                current_response=current_item,
                cumulative_cost=self.cumulative_cost,
                errors=self.errors,
                rate=self.get_rate()
            )


class ProcessingOrchestrator:
    """
    Simplified orchestrator for survey classification operations
    
    This class provides a unified interface for taxonomy generation and response classification
    without validation or taxonomy evolution.
    """
    
    def __init__(self):
        """Initialize the orchestrator"""
        pass
    
    
    def _aggregate_batch_metrics(
        self,
        results: List[ClassificationResult],
        start_time: float,
        model_name: str,
        final_taxonomy: List[HierarchicalTaxonomyEntry],
        final_taxonomy_version: str
    ) -> BatchProcessingMetrics:
        """
        Aggregate metrics from batch processing results.
        
        Args:
            results: List of classification results
            start_time: Processing start time
            model_name: Model used for processing
            final_taxonomy: Final taxonomy state
            final_taxonomy_version: Final taxonomy version
            
        Returns:
            BatchProcessingMetrics with aggregated metrics
        """
        # Initialize counters
        total_responses = len(results)
        successful_classifications = 0
        human_review_needed = 0
        errors = 0
        
        # Cost tracking
        total_cost = 0.0
        total_tokens = 0
        total_retries = 0
        
        # Process each result
        for result in results:
            if result.error:
                errors += 1
            else:
                successful_classifications += 1
                
            if result.needs_human_review:
                human_review_needed += 1
                
            # Aggregate retry attempts
            total_retries += result.retry_attempts
        
        # Calculate derived metrics
        processing_time = time.time() - start_time
        average_cost_per_response = total_cost / total_responses if total_responses > 0 else 0.0
        average_retries_per_response = total_retries / total_responses if total_responses > 0 else 0.0
        
        return BatchProcessingMetrics(
            total_responses=total_responses,
            successful_classifications=successful_classifications,
            human_review_needed=human_review_needed,
            errors=errors,
            total_cost_usd=total_cost,
            total_tokens=total_tokens,
            processing_time_seconds=processing_time,
            average_cost_per_response=average_cost_per_response,
            total_retry_attempts=total_retries,
            average_retries_per_response=average_retries_per_response,
            final_taxonomy=final_taxonomy,
            final_taxonomy_version=final_taxonomy_version
        )
    
    def _process_question_pipeline(
        self,
        question: str,
        response_objects: List[Any],
        sample_size: int,
        confidence_threshold: float,
        taxonomy_model: Optional[str],
        classification_model: Optional[str],
        max_retries: Optional[int],
        retry_delay: Optional[float],
        progress_callback: Optional[Callable],
        progressive_save_config: Optional[Dict[str, Any]],
        original_json_path: str,
        question_index: int,
        total_questions: int
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """
        Process a single question through the pipeline: taxonomy generation → classification.
        
        Args:
            question: The survey question
            response_objects: List of response objects
            sample_size: Sample size for taxonomy generation
            confidence_threshold: Confidence threshold for classification
            taxonomy_model: Model for taxonomy generation
            classification_model: Model for classification
            max_retries: Maximum retry attempts
            retry_delay: Delay between retries
            progress_callback: Progress callback function
            progressive_save_config: Progressive saving configuration
            original_json_path: Original JSON path for progressive saving
            question_index: Index of current question
            total_questions: Total number of questions
            
        Returns:
            Tuple of (taxonomy_result, taxonomy_metrics, classification_results, classification_metrics)
        """
        responses = [r.response_text for r in response_objects]
        
        # Step 1: Generate taxonomy
        print(f"\n📊 Generating taxonomy for question {question_index + 1}/{total_questions}...")
        taxonomy_result, taxonomy_metrics = self.generate_taxonomy(
            responses=responses,
            question=question,
            sample_size=sample_size,
            model_name=taxonomy_model,
            max_retries=max_retries,
            retry_delay=retry_delay
        )
        
        # Check if taxonomy generation failed
        if "error" in taxonomy_result:
            print(f"❌ Taxonomy generation failed: {taxonomy_result['error']}")
            return taxonomy_result, taxonomy_metrics, [], {}
        
        # Step 2: Classify responses
        print(f"\n🏷️  Classifying {len(responses)} responses...")
        
        # Convert taxonomy dictionaries back to HierarchicalTaxonomyEntry objects
        generated_taxonomy = [
            HierarchicalTaxonomyEntry(
                tier1=entry['tier1'],
                tier2=entry['tier2']
            ) for entry in taxonomy_result['taxonomy']
        ]
        
        classification_results, classification_metrics = self.classify_responses(
            responses=responses,
            question=question,
            taxonomy=generated_taxonomy,
            taxonomy_version=taxonomy_result.get('version', '1.0'),
            confidence_threshold=confidence_threshold,
            model_name=classification_model,
            max_retries=max_retries,
            response_objects=response_objects,
            retry_delay=retry_delay,
            progress_callback=progress_callback
        )
        
        # Print results summary
        print(f"✅ Completed question {question_index + 1}: {classification_metrics['successful_classifications']}/{len(responses)} classified")
        if classification_metrics['human_review_needed'] > 0:
            print(f"👥 Human review needed: {classification_metrics['human_review_needed']} responses")
        
        # Progressive saving if enabled
        if progressive_save_config and progressive_save_config.get('enabled', False):
            try:
                progressive_files = save_progressive_results(
                    question=question,
                    taxonomy_result=taxonomy_result,
                    taxonomy_metrics=taxonomy_metrics,
                    classification_results=classification_results,
                    classification_metrics=classification_metrics,
                    original_json_path=original_json_path,
                    output_dir=progressive_save_config['output_dir'],
                    question_index=question_index,
                    total_questions=total_questions
                )
            except Exception as e:
                print(f"⚠️  Warning: Progressive save failed for question {question_index + 1}: {e}")
        
        return taxonomy_result, taxonomy_metrics, classification_results, classification_metrics
    
    def generate_taxonomy(
        self,
        responses: List[str],
        question: str,
        sample_size: int = 200,
        model_name: Optional[str] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Orchestrate taxonomy generation from survey responses
        
        Args:
            responses: List of survey response strings
            question: The survey question that generated these responses
            sample_size: Number of responses to sample for taxonomy generation
            model_name: Model to use (uses system default if None)
            max_retries: Maximum retry attempts (uses system default if None)
            retry_delay: Delay between retries (uses system default if None)
            
        Returns:
            Tuple of (taxonomy_result, metrics)
        """
        # Initialize generator with system defaults or provided model
        generator = SurveyTaxonomyGenerator(model_name=model_name)
        
        # Generate taxonomy with metrics and retry logic
        result, metrics = generator.generate_taxonomy_with_metrics(
            responses=responses,
            question=question,
            sample_size=sample_size,
            max_retries=max_retries,
            retry_delay=retry_delay
        )
        
        return result, metrics
    
    def classify_responses_sequential(
        self,
        responses: List[str],
        question: str,
        taxonomy: List[str],
        taxonomy_version: str = "1.0",
        confidence_threshold: float = 0.6,
        model_name: Optional[str] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
        response_objects: Optional[List] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Orchestrate survey response classification (no taxonomy evolution)
        
        Args:
            responses: List of survey response strings
            question: The survey question
            taxonomy: List of hierarchical taxonomy entries
            taxonomy_version: Version of taxonomy being used
            confidence_threshold: Minimum confidence for accepting classification
            model_name: Model to use (uses system default if None)
            max_retries: Maximum retry attempts per response (uses system default if None)
            retry_delay: Delay between retries (uses system default if None)
            progress_callback: Optional callback for progress updates
                              
        Returns:
            Tuple of (classification_results, aggregate_metrics)
        """
        # Initialize classifier with system defaults or provided model
        classifier = SurveyResponseClassifier(model_name=model_name)
        
        # Process responses without taxonomy evolution
        classification_results = []
        
        start_time = time.time()
        total_cost = 0.0
        total_tokens = 0
        successful_classifications = 0
        human_review_needed = 0
        errors = 0
        total_retries = 0
        
        for i, response in enumerate(responses):
            try:
                # Classify response
                result, metrics = classifier.classify_response_with_metrics(
                    response=response,
                    question=question,
                    taxonomy=taxonomy,
                    confidence_threshold=confidence_threshold,
                    max_retries=max_retries,
                    retry_delay=retry_delay
                )
                
                # Update aggregated metrics
                total_cost += metrics["total_cost_usd"]
                total_tokens += metrics["total_tokens"]
                total_retries += metrics["retry_attempts"]
                
                if "error" in result:
                    errors += 1
                    result["response_id"] = f"response_{i}"
                    result["response_text"] = response
                    if response_objects and i < len(response_objects):
                        result["source_column"] = response_objects[i].source_column
                else:
                    successful_classifications += 1
                    if result.get("needs_human_review", False):
                        human_review_needed += 1
                    
                    # TO BE REMOVED
                    # # If taxonomy addition is suggested, flag for human review and assign "No Clear Category"
                    # if result.get("suggested_taxonomy_addition"):
                    #     result["needs_human_review"] = True
                    #     result["final_classification"] = "No Clear Category"
                    #     human_review_needed += 1
                
                result["response_id"] = f"response_{i}"
                result["response_text"] = response
                if response_objects and i < len(response_objects):
                    result["source_column"] = response_objects[i].source_column
                    result["stakeholder_type"] = response_objects[i].stakeholder_type
                classification_results.append(result)
                
                # Progress callback
                if progress_callback:
                    progress_callback(
                        completed=i + 1,
                        total=len(responses),
                        current_result=result,
                        current_response=response,
                        cumulative_cost=total_cost,
                        errors=errors,
                        rate=(i + 1) / (time.time() - start_time) if (time.time() - start_time) > 0 else 0
                    )
                    
            except Exception as e:
                errors += 1
                error_result = {
                    "response_id": f"response_{i}",
                    "response_text": response,
                    "error": str(e),
                    "needs_human_review": True
                }
                classification_results.append(error_result)
        
        # Calculate aggregate metrics
        processing_time = time.time() - start_time
        aggregate_metrics = {
            "model": classifier.model_name,
            "total_responses": len(responses),
            "successful_classifications": successful_classifications,
            "human_review_needed": human_review_needed,
            "errors": errors,
            "total_retry_attempts": total_retries,
            "average_retries_per_response": total_retries / len(responses) if responses else 0,
            "total_input_tokens": 0,  # Would need to aggregate from individual metrics
            "total_output_tokens": 0,  # Would need to aggregate from individual metrics
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "average_cost_per_response": total_cost / len(responses) if responses else 0,
            "cost_per_1m_input_usd": 0,  # Could be calculated from first result
            "cost_per_1m_output_usd": 0,  # Could be calculated from first result
            "processing_time_seconds": processing_time,
            "max_retries": max_retries or 0,
            "final_taxonomy": [entry.model_dump() for entry in taxonomy],  # Unchanged taxonomy
            "final_taxonomy_version": taxonomy_version  # Unchanged version
        }
        
        return classification_results, aggregate_metrics
    
    def _process_single_response(
        self,
        index: int,
        response: str,
        classifier: SurveyResponseClassifier,
        question: str,
        taxonomy: List[str],
        confidence_threshold: float,
        max_retries: Optional[int],
        retry_delay: Optional[float],
        response_objects: Optional[List]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Process a single response for concurrent execution"""
        try:
            # Classify response (same as sequential version)
            result, metrics = classifier.classify_response_with_metrics(
                response=response,
                question=question,
                taxonomy=taxonomy,
                confidence_threshold=confidence_threshold,
                max_retries=max_retries,
                retry_delay=retry_delay
            )
            
            # Add enrichment data (same as sequential version)
            result["response_id"] = f"response_{index}"
            result["response_text"] = response
            if response_objects and index < len(response_objects):
                result["source_column"] = response_objects[index].source_column
                result["stakeholder_type"] = response_objects[index].stakeholder_type
            
            return result, metrics
            
        except Exception as e:
            # Same error handling as sequential version
            error_result = {
                "response_id": f"response_{index}",
                "response_text": response,
                "error": str(e),
                "needs_human_review": True
            }
            error_metrics = {
                "total_cost_usd": 0.0,
                "total_tokens": 0,
                "retry_attempts": 0
            }
            return error_result, error_metrics
    
    def classify_responses_concurrent(
        self,
        responses: List[str],
        question: str,
        taxonomy: List[str],
        taxonomy_version: str = "1.0",
        confidence_threshold: float = 0.6,
        model_name: Optional[str] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
        response_objects: Optional[List] = None,
        max_workers: int = 5
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Concurrent implementation of response classification"""
        
        # Initialize classifier (same as sequential)
        classifier = SurveyResponseClassifier(model_name=model_name)
        
        # Initialize metrics tracking (same as sequential)
        start_time = time.time()
        total_cost = 0.0
        total_tokens = 0
        successful_classifications = 0
        human_review_needed = 0
        errors = 0
        total_retries = 0
        
        # Pre-allocate results array to maintain order
        classification_results = [None] * len(responses)
        completed_count = 0
        
        # Concurrent processing
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_index = {
                executor.submit(
                    self._process_single_response,
                    i, response, classifier, question, taxonomy,
                    confidence_threshold, max_retries, retry_delay, response_objects
                ): i for i, response in enumerate(responses)
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                completed_count += 1
                
                try:
                    result, metrics = future.result()
                    classification_results[index] = result
                    
                    # Update aggregated metrics (same logic as sequential)
                    total_cost += metrics["total_cost_usd"]
                    total_tokens += metrics["total_tokens"]
                    total_retries += metrics.get("retry_attempts", 0)
                    
                    if "error" in result:
                        errors += 1
                    else:
                        successful_classifications += 1
                        if result.get("needs_human_review", False):
                            human_review_needed += 1
                    
                    # Progress callback (same signature as sequential)
                    if progress_callback:
                        progress_callback(
                            completed=completed_count,
                            total=len(responses),
                            current_result=result,
                            current_response=responses[index],
                            cumulative_cost=total_cost,
                            errors=errors,
                            rate=completed_count / (time.time() - start_time) if (time.time() - start_time) > 0 else 0
                        )
                        
                except Exception as e:
                    errors += 1
                    error_result = {
                        "response_id": f"response_{index}",
                        "response_text": responses[index] if index < len(responses) else "unknown",
                        "error": str(e),
                        "needs_human_review": True
                    }
                    classification_results[index] = error_result
        
        # Calculate aggregate metrics (same as sequential)
        processing_time = time.time() - start_time
        aggregate_metrics = {
            "model": classifier.model_name,
            "total_responses": len(responses),
            "successful_classifications": successful_classifications,
            "human_review_needed": human_review_needed,
            "errors": errors,
            "total_retry_attempts": total_retries,
            "average_retries_per_response": total_retries / len(responses) if responses else 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "average_cost_per_response": total_cost / len(responses) if responses else 0,
            "cost_per_1m_input_usd": 0,
            "cost_per_1m_output_usd": 0,
            "processing_time_seconds": processing_time,
            "max_retries": max_retries or 0,
            "final_taxonomy": [entry.model_dump() for entry in taxonomy],
            "final_taxonomy_version": taxonomy_version
        }
        
        return classification_results, aggregate_metrics
    
    def classify_responses(
        self,
        responses: List[str],
        question: str,
        taxonomy: List[str],
        taxonomy_version: str = "1.0",
        confidence_threshold: float = 0.6,
        model_name: Optional[str] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
        response_objects: Optional[List] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Router method: chooses sequential or concurrent based on configuration
        """
        # Get max_workers from config
        processing_config = config_manager.get_processing_config()
        max_workers = processing_config.get("concurrent", {}).get("max_workers", 1)
        
        # Route to appropriate implementation
        if max_workers > 1:
            return self.classify_responses_concurrent(
                responses, question, taxonomy, taxonomy_version,
                confidence_threshold, model_name, max_retries, retry_delay,
                progress_callback, response_objects, max_workers
            )
        else:
            return self.classify_responses_sequential(
                responses, question, taxonomy, taxonomy_version,
                confidence_threshold, model_name, max_retries, retry_delay,
                progress_callback, response_objects
            )
    
    def workflow_full_pipeline(
        self,
        json_path: str,
        sample_size: int = 200,
        confidence_threshold: float = 0.6,
        taxonomy_model: Optional[str] = None,
        classification_model: Optional[str] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
        progressive_save_config: Optional[Dict[str, Any]] = None,
        debug_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Orchestrate full survey classification pipeline: load JSON → generate taxonomies → classify responses
        
        Args:
            json_path: Path to JSON file with survey responses
            sample_size: Number of responses to sample for taxonomy generation
            confidence_threshold: Minimum confidence for accepting classification
            taxonomy_model: Model for taxonomy generation (uses system default if None)
            classification_model: Model for response classification (uses system default if None)
            max_retries: Maximum retry attempts (uses system default if None)
            retry_delay: Delay between retries (uses system default if None)
            progress_callback: Optional callback for progress updates
            progressive_save_config: Optional configuration for progressive saving
                              
        Returns:
            Dictionary with all results
        """
        start_time = time.time()
        
        # Step 1: Load survey responses from JSON
        print("\n=== LOADING SURVEY RESPONSES ===")
        survey_responses = load_survey_responses(json_path, debug_config)
        
        # Step 2: Process each survey question
        taxonomy_results = {}
        classification_results = {}
        classification_metrics_by_question = {}
        final_taxonomies = {}
        overall_metrics = {
            "total_surveys": len(survey_responses),
            "total_responses": 0,
            "total_cost_usd": 0.0,
            "total_processing_time": 0.0,
            "taxonomy_generation_cost": 0.0,
            "classification_cost": 0.0
        }
        
        for i, (question, response_objects) in enumerate(survey_responses.items()):
            responses = [r.response_text for r in response_objects]
            
            if not responses:
                print(f"\n⚠️  No responses found for: {question[:60]}...")
                continue
                
            print(f"\n=== PROCESSING SURVEY {i+1}/{len(survey_responses)} ===")
            print(f"Question: {question[:80]}...")
            print(f"Responses: {len(responses)}")
            
            # Process question through the pipeline
            taxonomy_result, taxonomy_metrics, classification_result, classification_metrics = self._process_question_pipeline(
                question=question,
                response_objects=response_objects,
                sample_size=sample_size,
                confidence_threshold=confidence_threshold,
                taxonomy_model=taxonomy_model,
                classification_model=classification_model,
                max_retries=max_retries,
                retry_delay=retry_delay,
                progress_callback=progress_callback,
                progressive_save_config=progressive_save_config,
                original_json_path=json_path,
                question_index=i,
                total_questions=len(survey_responses)
            )
            
            # Store results
            taxonomy_results[question] = {
                "result": taxonomy_result,
                "metrics": taxonomy_metrics
            }
            classification_results[question] = classification_result
            classification_metrics_by_question[question] = classification_metrics
            
            # Update overall metrics
            overall_metrics["taxonomy_generation_cost"] += taxonomy_metrics["total_cost_usd"]
            overall_metrics["total_responses"] += len(responses)
            
            # Update costs and final taxonomy
            if classification_metrics:
                overall_metrics["classification_cost"] += classification_metrics.get("total_cost_usd", 0.0)
                
                # Final taxonomy is always the original taxonomy (no evolution)
                final_taxonomies[question] = {
                    "taxonomy": taxonomy_result.get('taxonomy', []),
                    "version": taxonomy_result.get('version', '1.0')
                }
        
        # Calculate final metrics
        overall_metrics["total_cost_usd"] = overall_metrics["taxonomy_generation_cost"] + overall_metrics["classification_cost"]
        overall_metrics["total_processing_time"] = time.time() - start_time
        
        return {
            "survey_responses": survey_responses,
            "taxonomy_results": taxonomy_results,
            "classification_results": classification_results,
            "classification_metrics": classification_metrics_by_question,
            "final_taxonomies": final_taxonomies,
            "aggregate_metrics": overall_metrics
        }
    
    def workflow_taxonomy_only(
        self,
        json_path: str,
        sample_size: int = 200,
        taxonomy_model: Optional[str] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        debug_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Orchestrate taxonomy generation only (no classification)
        """
        start_time = time.time()
        
        # Step 1: Load survey responses from JSON
        print("\n=== LOADING SURVEY RESPONSES ===")
        survey_responses = load_survey_responses(json_path, debug_config)
        
        # Step 2: Process each survey question for taxonomy generation only
        taxonomy_results = {}
        overall_metrics = {
            "total_surveys": len(survey_responses),
            "total_responses": 0,
            "total_cost_usd": 0.0,
            "total_processing_time": 0.0,
            "taxonomy_generation_cost": 0.0
        }
        
        for i, (question, response_objects) in enumerate(survey_responses.items()):
            responses = [r.response_text for r in response_objects]
            
            if not responses:
                print(f"\n⚠️  No responses found for: {question[:60]}...")
                continue
                
            print(f"\n=== GENERATING TAXONOMY {i+1}/{len(survey_responses)} ===")
            print(f"Question: {question[:80]}...")
            print(f"Responses: {len(responses)}")
            
            # Generate taxonomy only
            print(f"\n📊 Generating taxonomy for question {i + 1}/{len(survey_responses)}...")
            taxonomy_result, taxonomy_metrics = self.generate_taxonomy(
                responses=responses,
                question=question,
                sample_size=sample_size,
                model_name=taxonomy_model,
                max_retries=max_retries,
                retry_delay=retry_delay
            )
            
            # Check if taxonomy generation failed
            if "error" in taxonomy_result:
                print(f"❌ Taxonomy generation failed: {taxonomy_result['error']}")
                continue
                
            print(f"✅ Completed taxonomy generation for question {i + 1}")
            
            # Store results
            taxonomy_results[question] = {
                "result": taxonomy_result,
                "metrics": taxonomy_metrics
            }
            
            # Update overall metrics
            overall_metrics["taxonomy_generation_cost"] += taxonomy_metrics["total_cost_usd"]
            overall_metrics["total_responses"] += len(responses)
        
        # Calculate final metrics
        overall_metrics["total_cost_usd"] = overall_metrics["taxonomy_generation_cost"]
        overall_metrics["total_processing_time"] = time.time() - start_time
        
        return {
            "survey_responses": survey_responses,
            "taxonomy_results": taxonomy_results,
            "aggregate_metrics": overall_metrics
        }
    
    def workflow_classification_only(
        self,
        json_path: str,
        taxonomy_path: Optional[str] = None,
        taxonomy_dict: Optional[Dict[str, Any]] = None,
        confidence_threshold: float = 0.6,
        classification_model: Optional[str] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        progress_callback: Optional[Callable] = None,
        debug_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Orchestrate classification only with existing taxonomy (no taxonomy evolution)
        """
        start_time = time.time()
        
        # Step 1: Load survey responses from JSON
        print("\n=== LOADING SURVEY RESPONSES ===")
        survey_responses = load_survey_responses(json_path, debug_config)
        
        # Step 2: Load existing taxonomies
        print("\n=== LOADING EXISTING TAXONOMIES ===")
        if taxonomy_path:
            import json
            with open(taxonomy_path, 'r', encoding='utf-8') as f:
                taxonomy_data = json.load(f)
        elif taxonomy_dict:
            taxonomy_data = taxonomy_dict
        else:
            raise ValueError("Either taxonomy_path or taxonomy_dict must be provided")
        
        # Step 3: Process each survey question
        classification_results = {}
        classification_metrics_by_question = {}
        final_taxonomies = {}
        overall_metrics = {
            "total_surveys": len(survey_responses),
            "total_responses": 0,
            "total_cost_usd": 0.0,
            "total_processing_time": 0.0,
            "classification_cost": 0.0
        }
        
        for i, (question, response_objects) in enumerate(survey_responses.items()):
            responses = [r.response_text for r in response_objects]
            
            if not responses:
                print(f"\n⚠️  No responses found for: {question[:60]}...")
                continue
            
            # Get taxonomy for this question
            if question in taxonomy_data.get('final_taxonomies', {}):
                question_taxonomy_data = taxonomy_data['final_taxonomies'][question]
                taxonomy_version = question_taxonomy_data.get('version', '1.0')
                taxonomy_entries = question_taxonomy_data.get('taxonomy', [])
            elif question in taxonomy_data.get('taxonomy_results', {}):
                question_taxonomy_data = taxonomy_data['taxonomy_results'][question]['result']
                taxonomy_version = question_taxonomy_data.get('version', '1.0')
                taxonomy_entries = question_taxonomy_data.get('taxonomy', [])
            else:
                print(f"⚠️  No taxonomy found for question: {question[:60]}...")
                continue
                
            print(f"\n=== CLASSIFYING SURVEY {i+1}/{len(survey_responses)} ===")
            print(f"Question: {question[:80]}...")
            print(f"Responses: {len(responses)}")
            print(f"Taxonomy entries: {len(taxonomy_entries)}")
            
            # Convert to HierarchicalTaxonomyEntry objects
            taxonomy_objects = [
                HierarchicalTaxonomyEntry(
                    tier1=entry['tier1'] if isinstance(entry, dict) else entry.tier1,
                    tier2=entry['tier2'] if isinstance(entry, dict) else entry.tier2
                ) for entry in taxonomy_entries
            ]
            
            # Classify responses
            classification_result, classification_metrics = self.classify_responses(
                responses=responses,
                question=question,
                taxonomy=taxonomy_objects,
                taxonomy_version=taxonomy_version,
                confidence_threshold=confidence_threshold,
                model_name=classification_model,
                max_retries=max_retries,
                retry_delay=retry_delay,
                progress_callback=progress_callback,
                response_objects=response_objects
            )
            
            print(f"✅ Completed classification for question {i + 1}: {classification_metrics['successful_classifications']}/{len(responses)} classified")
            if classification_metrics['human_review_needed'] > 0:
                print(f"👥 Human review needed: {classification_metrics['human_review_needed']} responses")
            
            # Store results
            classification_results[question] = classification_result
            classification_metrics_by_question[question] = classification_metrics
            
            # Update final taxonomy (unchanged)
            final_taxonomies[question] = {
                "taxonomy": [entry.model_dump() for entry in taxonomy_objects],
                "version": taxonomy_version
            }
            
            # Update overall metrics
            overall_metrics["total_responses"] += len(responses)
            overall_metrics["classification_cost"] += classification_metrics.get("total_cost_usd", 0.0)
        
        # Calculate final metrics
        overall_metrics["total_cost_usd"] = overall_metrics["classification_cost"]
        overall_metrics["total_processing_time"] = time.time() - start_time
        
        return {
            "survey_responses": survey_responses,
            "classification_results": classification_results,
            "classification_metrics": classification_metrics_by_question,
            "final_taxonomies": final_taxonomies,
            "aggregate_metrics": overall_metrics
        }
    
    def workflow_analyze_output(
        self,
        input_filepath: str,
        output_folder: str = 'analysis_results'
    ) -> Dict[str, Any]:
        """
        Orchestrate output analysis to generate charts and analysis CSV files
        """
        from pathlib import Path
        
        print(f"\n=== STARTING OUTPUT ANALYSIS ===")
        
        # Delegate to AnalysisReportGenerator for all the actual work
        AnalysisReportGenerator.process_unified_data(input_filepath, output_folder)
        
        # Return analysis results in expected format for orchestrator compatibility
        output_path = Path(output_folder)
        charts_path = output_path / 'charts'
        tier1_csv_path = output_path / 'tier1_analysis.csv'
        tier2_csv_path = output_path / 'tier2_analysis.csv'
        
        # Count chart files
        chart_files = list(charts_path.glob('*.png')) if charts_path.exists() else []
        chart_file_paths = [str(chart) for chart in chart_files]
        
        # Load survey data to get statistics for return values
        survey_data = AnalysisReportGenerator.load_unified_data(input_filepath)
        total_questions = len(survey_data['survey_questions'])
        
        # Count DataFrame rows (approximation)
        tier1_categories = 0
        tier2_categories = 0
        for question in survey_data['survey_questions']:
            tier1_categories += len(question['tier1_summary'])
            tier2_categories += len(question['tier2_detailed'])
        
        return {
            "analysis_complete": True,
            "output_directory": str(output_path.absolute()),
            "tier1_csv": str(tier1_csv_path),
            "tier2_csv": str(tier2_csv_path),
            "chart_files": chart_file_paths,
            "total_questions": total_questions,
            "total_tier1_categories": tier1_categories,
            "total_tier2_categories": tier2_categories
        }


# Global orchestrator instance
orchestrator = ProcessingOrchestrator()