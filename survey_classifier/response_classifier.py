import time
from typing import Dict, Any, List, Tuple, Optional, Callable
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_community.callbacks import get_openai_callback
from concurrent.futures import ThreadPoolExecutor, as_completed

from .survey_config_manager import config_manager
from .survey_cost_tracker import MetricsAggregator, CostTracker
from .classification_data_models import SurveyResponseTagging, HierarchicalTaxonomyEntry
from .config.prompts import CLASSIFICATION_PROMPT


class SurveyResponseClassifier:
    """Survey response classification and tagging system (simplified - no validation)"""
    
    def __init__(self, model_name: Optional[str] = None, openai_api_key: Optional[str] = None):
        """
        Initialize the survey response classifier
        
        Args:
            model_name: OpenAI model to use. If None, uses default from config
            openai_api_key: OpenAI API key. If None, will use OPENAI_API_KEY env var
        """
        if openai_api_key:
            import os
            os.environ["OPENAI_API_KEY"] = openai_api_key
        
        # Get model configuration
        if model_name is None:
            defaults = config_manager.get_default_models()
            model_name = defaults.get("classification", defaults.get("taxonomy", "gpt-4o-mini"))
        
        self.model_name = model_name
        model_settings = config_manager.get_model_settings()
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=model_settings["temperature"],
            model_kwargs={"response_format": model_settings["response_format"]}
        )
        
        # Initialize cost tracker and parser
        self.cost_tracker = CostTracker(model_name)
        self.parser = PydanticOutputParser(pydantic_object=SurveyResponseTagging)
        self._setup_prompt()
    
    def change_model(self, model_name: str):
        """Change the model for testing different models"""
        self.model_name = model_name
        model_settings = config_manager.get_model_settings()
        
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=model_settings["temperature"],
            model_kwargs={"response_format": model_settings["response_format"]}
        )
        
        self.cost_tracker = CostTracker(model_name)
        print(f"Model changed to: {model_name}")
    
    def _setup_prompt(self):
        """Setup the response classification prompt template"""
        prompt_text = CLASSIFICATION_PROMPT
        self.prompt = ChatPromptTemplate.from_template(prompt_text)
    
    def _format_taxonomy_for_prompt(self, taxonomy: List[HierarchicalTaxonomyEntry]) -> str:
        """
        Convert hierarchical taxonomy to structured format for LLM prompt
        
        Args:
            taxonomy: List of hierarchical taxonomy entries
            
        Returns:
            Formatted taxonomy string for prompt
        """
        # Create a copy of the taxonomy and add the default categories
        taxonomy_with_defaults = taxonomy.copy()
        
        # Add "No Clear Category" if not already present
        has_no_clear_category = any(
            entry.tier1 == "Unclassifiable" and entry.tier2 == "No Clear Category" 
            for entry in taxonomy_with_defaults
        )
        
        if not has_no_clear_category:
            from .classification_data_models import HierarchicalTaxonomyEntry
            no_clear_entry = HierarchicalTaxonomyEntry(
                tier1="Unclassifiable",
                tier2="Missing Category"
            )
            taxonomy_with_defaults.append(no_clear_entry)
        
        # Add "Unclassifiable" if not already present
        has_unclassifiable = any(
            entry.tier1 == "Unclassifiable" and entry.tier2 == "Unclear Response" 
            for entry in taxonomy_with_defaults
        )
        
        if not has_unclassifiable:
            from .classification_data_models import HierarchicalTaxonomyEntry
            unclassifiable_entry = HierarchicalTaxonomyEntry(
                tier1="Unclassifiable",
                tier2="Meaningless Response"
            )
            taxonomy_with_defaults.append(unclassifiable_entry)
        
        formatted_taxonomy = ""
        
        # Group by tier1 for better readability
        tier1_groups = {}
        for entry in taxonomy_with_defaults:
            if entry.tier1 not in tier1_groups:
                tier1_groups[entry.tier1] = []
            tier1_groups[entry.tier1].append(entry.tier2)
        
        count = 0
        for tier1, tier2_list in tier1_groups.items():
            # formatted_taxonomy += f"\n**{tier1}:**\n"
            for tier2 in tier2_list:
                formatted_taxonomy += f"{count}. {tier1} - {tier2}\n"
                count += 1
        
        return formatted_taxonomy.strip()
    
    def _validate_classification_against_taxonomy(
        self, 
        parsed_result,
        taxonomy: List[HierarchicalTaxonomyEntry]
    ) -> None:
        """
        Validate that all classified categories exist in the given taxonomy
        
        Args:
            parsed_result: Parsed SurveyResponseTagging result from LLM
            taxonomy: List of hierarchical taxonomy entries
            
        Raises:
            TaxonomyValidationError: If any categories are invalid
        """
        from .classification_data_models import TaxonomyValidationError
        
        # Build valid tier1 -> set of tier2 mapping including auto-added defaults
        taxonomy_with_defaults = taxonomy.copy()
        
        # Add "No Clear Category" if not already present
        has_no_clear_category = any(
            entry.tier1 == "Unclassifiable" and entry.tier2 == "Missing Category" 
            for entry in taxonomy_with_defaults
        )
        
        if not has_no_clear_category:
            from .classification_data_models import HierarchicalTaxonomyEntry
            no_clear_entry = HierarchicalTaxonomyEntry(
                tier1="Unclassifiable",
                tier2="Missing Category"
            )
            taxonomy_with_defaults.append(no_clear_entry)
        
        # Add "Unclassifiable" if not already present
        has_unclassifiable = any(
            entry.tier1 == "Unclassifiable" and entry.tier2 == "Unclear Response" 
            for entry in taxonomy_with_defaults
        )
        
        if not has_unclassifiable:
            from .classification_data_models import HierarchicalTaxonomyEntry
            unclassifiable_entry = HierarchicalTaxonomyEntry(
                tier1="Unclassifiable",
                tier2="Unclear Response"
            )
            taxonomy_with_defaults.append(unclassifiable_entry)
        
        # Build tier1 -> set of tier2 mapping
        tier1_to_tier2_map = {}
        for entry in taxonomy_with_defaults:
            if entry.tier1 not in tier1_to_tier2_map:
                tier1_to_tier2_map[entry.tier1] = set()
            tier1_to_tier2_map[entry.tier1].add(entry.tier2)
        
        # Validate each category assignment
        invalid_categories = []
        
        for category in parsed_result.classification.categories:
            tier1 = category.tier1
            tier2 = category.tier2
            
            # Check if tier1 exists in taxonomy
            if tier1 not in tier1_to_tier2_map:
                invalid_categories.append(f"Unknown tier1 '{tier1}' (tier2: '{tier2}')")
                continue
            
            # Check if tier2 exists under this tier1
            if tier2 not in tier1_to_tier2_map[tier1]:
                invalid_categories.append(f"tier2 '{tier2}' does not belong under tier1 '{tier1}'")
        
        # Raise error if any invalid categories found
        if invalid_categories:
            error_msg = f"Invalid taxonomy categories found: {'; '.join(invalid_categories)}"
            raise TaxonomyValidationError(error_msg)
    
    def _parse_combined_category(self, combined_category: str) -> tuple[str, str]:
        """
        Parse combined category string into tier1 and tier2 components.
        
        Args:
            combined_category: Category string in format "tier1 - tier2"
            
        Returns:
            Tuple of (tier1, tier2)
            
        Note:
            Edge cases return "NULL" values to allow validation step to handle retries:
            - Missing delimiter: entire value in tier1, "NULL" for tier2
            - Empty/missing value: "NULL" for both tier1 and tier2
        """
        if not combined_category or not isinstance(combined_category, str):
            return "NULL", "NULL"
        
        combined_category = combined_category.strip()
        if not combined_category:
            return "NULL", "NULL"
        
        # Split on " - " delimiter
        parts = combined_category.split(" - ", 1)
        
        if len(parts) == 2:
            tier1 = parts[0].strip()
            tier2 = parts[1].strip()
            return tier1 or "NULL", tier2 or "NULL"
        else:
            # Missing delimiter: put entire value in tier1, NULL for tier2
            return combined_category, "NULL"
    
    def classify_response_with_metrics(
        self,
        response: str,
        question: str,
        taxonomy: List[HierarchicalTaxonomyEntry],
        confidence_threshold: float = 0.6,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Classify a survey response with metrics tracking (no validation)
        
        Args:
            response: The survey response text to classify
            question: The survey question
            taxonomy: List of hierarchical taxonomy entries
            confidence_threshold: Minimum confidence threshold
            max_retries: Maximum retry attempts
            retry_delay: Delay between retries
            
        Returns:
            Tuple of (classification_result, metrics)
        """
        # Get retry configuration
        processing_config = config_manager.get_processing_config()
        if max_retries is None:
            max_retries = processing_config.get("max_retries", 3)
        if retry_delay is None:
            retry_delay = processing_config.get("retry_delay", 2.0)
        
        retry_count = 0
        last_error = None
        
        while retry_count <= max_retries:
            try:
                with get_openai_callback() as cb:
                    # Format taxonomy for prompt
                    formatted_taxonomy = self._format_taxonomy_for_prompt(taxonomy)
                    
                    # Create messages using the prompt template
                    messages = self.prompt.format_messages(
                        question=question,
                        response=response,
                        taxonomy=formatted_taxonomy,
                        format_instructions=self.parser.get_format_instructions()
                    )
                    
                    # Get LLM response
                    llm_response = self.llm.invoke(messages)
                    
                    # For DEBUGGING
                    # print(messages[0].content)                    
                    # print(llm_response.content)
                    
                    # Parse the structured output
                    parsed_result = self.parser.parse(llm_response.content)
                    
                    # Post-process combined categories into tier1/tier2
                    for category in parsed_result.classification.categories:
                        if hasattr(category, 'category') and category.category:
                            tier1, tier2 = self._parse_combined_category(category.category)
                            category.tier1 = tier1
                            category.tier2 = tier2
                    
                    # Validate that classified categories exist in the given taxonomy
                    processing_config = config_manager.get_processing_config()
                    validation_config = config_manager.get_validation_config()
                    
                    if validation_config["response_classification"].get("validate_taxonomy_membership", True):
                        self._validate_classification_against_taxonomy(parsed_result, taxonomy)
                    
                    # Calculate costs
                    costs = self.cost_tracker.calculate_cost(
                        input_tokens=cb.prompt_tokens,
                        output_tokens=cb.completion_tokens
                    )
                    
                    # Convert to dictionary format
                    result_dict = {
                        "categories": [
                            {
                                "tier1": cat.tier1,
                                "tier2": cat.tier2,
                                "confidence": cat.confidence,
                                "rationale": cat.rationale,
                                "category": cat.tier2  # For backward compatibility
                            }
                            for cat in parsed_result.classification.categories
                        ],
                        "needs_human_review": parsed_result.classification.needs_human_review,
                        "review_reason": parsed_result.classification.review_reason,
                        "model_used": self.model_name,
                        "retry_attempts": retry_count
                    }
                    
                    # Check confidence threshold and mark for human review if needed
                    low_confidence_categories = [
                        cat for cat in result_dict["categories"] 
                        if cat["confidence"] < confidence_threshold
                    ]
                    
                    if low_confidence_categories and result_dict["needs_human_review"]==False:
                        result_dict["needs_human_review"] = True
                        result_dict["review_reason"] = "Low confidence classification"
                    
                    # Create metrics dictionary
                    metrics = {
                        "total_cost_usd": costs["total_cost_usd"],
                        "total_tokens": cb.total_tokens,
                        "input_tokens": cb.prompt_tokens,
                        "output_tokens": cb.completion_tokens,
                        "model": self.model_name,
                        "retry_attempts": retry_count,
                        "cost_per_1m_input_usd": costs["cost_per_1m_input_usd"],
                        "cost_per_1m_output_usd": costs["cost_per_1m_output_usd"]
                    }
                    
                    return result_dict, metrics
                    
            except Exception as e:
                last_error = e
                retry_count += 1
                
                if retry_count <= max_retries:
                    print(f"⚠️  Classification failed (attempt {retry_count}/{max_retries + 1}): {str(e)}")
                    if retry_delay > 0:
                        time.sleep(retry_delay)
                else:
                    # Max retries exceeded
                    error_result = {
                        "error": f"Classification failed after {max_retries + 1} attempts: {str(last_error)}",
                        "needs_human_review": True,
                        "model_used": self.model_name,
                        "retry_attempts": retry_count - 1
                    }
                    
                    error_metrics = {
                        "total_cost_usd": 0.0,
                        "total_tokens": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "model": self.model_name,
                        "retry_attempts": retry_count - 1,
                        "cost_per_1m_input_usd": 0.0,
                        "cost_per_1m_output_usd": 0.0
                    }
                    
                    return error_result, error_metrics
        
        # This should never be reached, but just in case
        return {
            "error": "Unexpected error in classification loop",
            "needs_human_review": True,
            "model_used": self.model_name
        }, {
            "total_cost_usd": 0.0,
            "total_tokens": 0,
            "model": self.model_name,
            "retry_attempts": max_retries
        }
    
    def _initialize_batch_processing(self, items: List) -> Tuple[MetricsAggregator, List]:
        """Initialize batch processing with metrics aggregator"""
        metrics_agg = MetricsAggregator()
        all_results = []
        return metrics_agg, all_results
    
    def _finalize_results(self, results: List, metrics_agg: MetricsAggregator, sort_by_index: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Finalize and return processed results with metrics
        
        Args:
            results: List of results (may include tuples with indices for concurrent processing)
            metrics_agg: MetricsAggregator instance with accumulated metrics
            sort_by_index: Whether to sort results by original question index
            
        Returns:
            Tuple of (final_results, final_metrics)
        """
        if sort_by_index:
            # Sort results by original order for concurrent processing
            results.sort(key=lambda x: x[0])
            sorted_results = [r[1] for r in results]
        else:
            # Results are already in order for sequential processing
            sorted_results = results
        
        return sorted_results, metrics_agg.get_final_metrics()
    
    def batch_classify_responses(
        self,
        responses: List[str],
        question: str,
        taxonomy: List[HierarchicalTaxonomyEntry],
        confidence_threshold: float = 0.6,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        max_workers: Optional[int] = None,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Classify multiple responses in batch with optional concurrency
        
        Args:
            responses: List of response texts to classify
            question: The survey question
            taxonomy: List of hierarchical taxonomy entries
            confidence_threshold: Minimum confidence threshold
            max_retries: Maximum retry attempts per response
            retry_delay: Delay between retries
            max_workers: Maximum concurrent workers (None for sequential)
            progress_callback: Optional progress callback function
            
        Returns:
            Tuple of (classification_results, aggregate_metrics)
        """
        metrics_agg, all_results = self._initialize_batch_processing(responses)
        
        if max_workers and max_workers > 1:
            # Concurrent processing
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_index = {
                    executor.submit(
                        self.classify_response_with_metrics,
                        response, question, taxonomy, confidence_threshold, max_retries, retry_delay
                    ): i for i, response in enumerate(responses)
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    try:
                        result, metrics = future.result()
                        metrics_agg.add_metrics(metrics)
                        all_results.append((index, result))
                        
                        if progress_callback:
                            progress_callback(len(all_results), len(responses))
                            
                    except Exception as e:
                        error_result = {
                            "error": str(e),
                            "needs_human_review": True,
                            "model_used": self.model_name
                        }
                        all_results.append((index, error_result))
            
            return self._finalize_results(all_results, metrics_agg, sort_by_index=True)
        
        else:
            # Sequential processing
            for i, response in enumerate(responses):
                result, metrics = self.classify_response_with_metrics(
                    response, question, taxonomy, confidence_threshold, max_retries, retry_delay
                )
                metrics_agg.add_metrics(metrics)
                all_results.append(result)
                
                if progress_callback:
                    progress_callback(i + 1, len(responses))
            
            return self._finalize_results(all_results, metrics_agg)