import time
from typing import Dict, Any, List, Tuple, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_community.callbacks import get_openai_callback

from .survey_config_manager import config_manager
from .survey_cost_tracker import CostTracker
from .classification_data_models import SurveyTaxonomy, HierarchicalTaxonomyEntry, ValidationResult
from .config.prompts import TAXONOMY_GENERATION_PROMPT


class SurveyTaxonomyGenerator:
    """Survey response taxonomy generation system"""
    
    def __init__(self, model_name: Optional[str] = None, openai_api_key: Optional[str] = None):
        """
        Initialize the survey taxonomy generator
        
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
            model_name = defaults["taxonomy"]
        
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
        self.parser = PydanticOutputParser(pydantic_object=SurveyTaxonomy)
        self._setup_prompt()
    
    def change_model(self, model_name: str):
        """
        Change the model for testing different models
        
        Args:
            model_name: New model name to use
        """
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
        """Setup the prompt template for taxonomy generation"""
        
        # Use the simple prompt from prompts.py
        prompt_text = TAXONOMY_GENERATION_PROMPT
        
        # Add format instructions
        format_instructions = self.parser.get_format_instructions()
        self.prompt = ChatPromptTemplate.from_template(
            prompt_text + "\n\n{format_instructions}"
        )
    
    def _prepare_responses_text(self, responses: List[str]) -> str:
        """
        Prepare survey responses text for taxonomy generation
        
        Args:
            responses: List of survey response strings
            
        Returns:
            Formatted responses text for LLM analysis
        """
        response_texts = []
        
        for i, response in enumerate(responses, 1):
            # Clean and format each response
            clean_response = str(response).strip()
            if clean_response:  # Only include non-empty responses
                response_texts.append(f"Response {i}: {clean_response}")
        
        return "\n\n".join(response_texts)
    
    def _validate_taxonomy(self, taxonomy: SurveyTaxonomy) -> ValidationResult:
        """
        Validate the generated taxonomy against critical requirements
        
        Args:
            taxonomy: Generated taxonomy object
            
        Returns:
            ValidationResult with errors and warnings
        """
        errors = []
        warnings = []
        
        # Get validation config
        validation_config = config_manager.get_validation_config()
        taxonomy_validation = validation_config["taxonomy"]
        
        # Hierarchical taxonomy validation
        min_categories = taxonomy_validation.get("min_categories", 2)
        max_categories = taxonomy_validation.get("max_categories", 99)
        num_categories = len(taxonomy.taxonomy)
        
        if num_categories < min_categories:
            errors.append(f"Only {num_categories} category(ies) generated (requires at least {min_categories})")
        elif num_categories > max_categories:
            warnings.append(f"Many categories generated: {num_categories} (recommended maximum: {max_categories})")
        
        # Validate hierarchical structure
        tier1_categories = set()
        tier2_categories = set()
        
        for entry in taxonomy.taxonomy:
            # Validate each entry is a proper HierarchicalTaxonomyEntry
            if not isinstance(entry, HierarchicalTaxonomyEntry):
                errors.append(f"Invalid entry type: {type(entry)}")
                continue
                
            # Validate tier1 name
            if len(entry.tier1.strip()) < 2:
                errors.append(f"Tier1 name too short: '{entry.tier1}'")
            if entry.tier1.strip() != entry.tier1:
                warnings.append(f"Tier1 name has extra whitespace: '{entry.tier1}'")
                
            # Validate tier2 name
            if len(entry.tier2.strip()) < 2:
                errors.append(f"Tier2 name too short: '{entry.tier2}'")
            if entry.tier2.strip() != entry.tier2:
                warnings.append(f"Tier2 name has extra whitespace: '{entry.tier2}'")
                
            tier1_categories.add(entry.tier1)
            tier2_categories.add(entry.tier2)
        
        # Check for reasonable tier1 distribution
        num_tier1 = len(tier1_categories)
        if num_tier1 < 2:
            errors.append(f"Too few tier1 categories: {num_tier1} (need at least 2)")
        elif num_tier1 > 8:
            warnings.append(f"Many tier1 categories: {num_tier1} (recommended maximum: 8)")
            
        # Check for tier2 uniqueness
        if len(tier2_categories) != len(taxonomy.taxonomy):
            errors.append("Duplicate tier2 categories found - each tier2 must be unique")
        
        is_valid = len(errors) == 0
        return ValidationResult(valid=is_valid, errors=errors, warnings=warnings)
    
    def generate_taxonomy_with_metrics(
        self,
        responses: List[str],
        question: str,
        sample_size: int = 200,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Generate survey taxonomy with cost and token metrics (with retry logic)
        
        Args:
            responses: List of survey response strings
            question: The survey question that generated these responses
            sample_size: Number of responses to sample for taxonomy generation
            max_retries: Maximum number of retry attempts (uses config default if None)
            retry_delay: Delay between retries in seconds (uses config default if None)
            
        Returns:
            Tuple of (taxonomy_result, metrics)
            
            taxonomy_result: {
                "taxonomy": {...},
                "validation": {...},
                "raw_response": "...",
                "model_used": "...",
                "retry_info": {...}  # Added for successful retries
            }
            
            metrics: {
                "input_tokens": int,
                "output_tokens": int,
                "total_tokens": int,
                "total_cost_usd": float,
                "model": str,
                "cost_per_1m_input_usd": float,
                "cost_per_1m_output_usd": float,
                "retry_attempts": int
            }
        """
        
        # Get processing config if parameters not provided
        if max_retries is None or retry_delay is None:
            processing_config = config_manager.get_processing_config()
            concurrent_config = processing_config["concurrent"]
            if max_retries is None:
                max_retries = concurrent_config["max_retries"]
            if retry_delay is None:
                retry_delay = concurrent_config["retry_delay"]
        
        # Validate input
        if not responses:
            raise ValueError("No responses provided")
        
        # Sample responses if we have more than sample_size
        import random
        if len(responses) > sample_size:
            sampled_responses = random.sample(responses, sample_size)
        else:
            sampled_responses = responses
        
        # Prepare responses text
        responses_text = self._prepare_responses_text(sampled_responses)
        
        # Format prompt (same for all attempts)
        formatted_prompt = self.prompt.format(
            question=question,
            responses=responses_text,
            format_instructions=self.parser.get_format_instructions()
        )
        
        # Initialize tracking variables
        last_error = None
        attempt_failures = []
        
        # Get model cost information
        model_costs = self.cost_tracker.get_model_costs()
        total_metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "total_cost_usd": 0.0,
            "model": self.model_name,
            "cost_per_1m_input_usd": model_costs["input_cost_per_1m"],
            "cost_per_1m_output_usd": model_costs["output_cost_per_1m"],
            "retry_attempts": 0
        }
        
        # Retry loop
        for attempt in range(max_retries + 1):  # +1 for initial attempt
            try:
                # Use LangChain's cost tracking
                with get_openai_callback() as cb:
                    # Generate taxonomy
                    response = self.llm.invoke(formatted_prompt)
                    taxonomy = self.parser.parse(response.content)
                    
                    # Validate results
                    validation_results = self._validate_taxonomy(taxonomy)
                    
                    # Accumulate metrics from all attempts
                    total_metrics["input_tokens"] += cb.prompt_tokens
                    total_metrics["output_tokens"] += cb.completion_tokens
                    total_metrics["total_tokens"] += cb.total_tokens
                    total_metrics["total_cost_usd"] += cb.total_cost
                    total_metrics["retry_attempts"] = attempt
                    
                    # Check if validation passed
                    if validation_results.valid:
                        # Successful generation
                        taxonomy_result = {
                            "taxonomy": [entry.model_dump() for entry in taxonomy.taxonomy],
                            "version": taxonomy.version,
                            "created_from_sample_size": len(sampled_responses),
                            "validation": validation_results.model_dump(),
                            "raw_response": response.content,
                            "model_used": self.model_name,
                            "hierarchical_info": {
                                "tier1_categories": taxonomy.get_tier1_categories(),
                                "total_tier1": len(taxonomy.get_tier1_categories()),
                                "total_tier2": len(taxonomy.taxonomy)
                            }
                        }
                        
                        # Add retry info if there were retries
                        if attempt > 0:
                            taxonomy_result["retry_info"] = {
                                "attempts_made": attempt + 1,
                                "success_on_attempt": attempt + 1,
                                "previous_failures": attempt_failures
                            }
                        
                        return taxonomy_result, total_metrics
                    else:
                        # Validation failed, record failure reason
                        failure_reason = f"Attempt {attempt + 1}: " + "; ".join(validation_results.errors)
                        attempt_failures.append(failure_reason)
                        
                        # If this is not the last attempt, wait and retry
                        if attempt < max_retries:
                            # Exponential backoff: delay * (2^attempt)
                            wait_time = retry_delay * (2 ** attempt)
                            time.sleep(wait_time)
                            continue
                        else:
                            # All attempts failed validation
                            error_result = {
                                "error": "Failed to generate valid taxonomy after all retry attempts",
                                "retry_needed": False,  # Max retries reached
                                "model_used": self.model_name,
                                "failure_details": {
                                    "attempts_made": attempt + 1,
                                    "attempt_failures": attempt_failures
                                }
                            }
                            
                            return error_result, total_metrics
                        
            except Exception as e:
                last_error = e
                total_metrics["retry_attempts"] = attempt
                
                # Record parsing/generation failure
                failure_reason = f"Attempt {attempt + 1}: {type(e).__name__}: {str(e)}"
                attempt_failures.append(failure_reason)
                
                # If this is not the last attempt, wait and retry
                if attempt < max_retries:
                    # Exponential backoff: delay * (2^attempt)
                    wait_time = retry_delay * (2 ** attempt)
                    time.sleep(wait_time)
                    continue
                else:
                    # Final attempt failed with exception
                    error_result = {
                        "error": f"Failed to generate taxonomy after {max_retries + 1} attempts: {str(last_error)}",
                        "error_type": type(last_error).__name__,
                        "retry_needed": False,  # Max retries reached
                        "model_used": self.model_name,
                        "failure_details": {
                            "attempts_made": attempt + 1,
                            "attempt_failures": attempt_failures
                        }
                    }
                    
                    return error_result, total_metrics
    
    def generate_taxonomy(
        self,
        responses: List[str],
        question: str,
        sample_size: int = 200,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Generate taxonomy without metrics (backward compatibility)
        """
        result, _ = self.generate_taxonomy_with_metrics(
            responses, question, sample_size, max_retries, retry_delay
        )
        return result
    
    def print_cost_summary(self, metrics: Dict[str, Any]):
        """
        Print a formatted cost summary
        
        Args:
            metrics: Metrics dictionary from generate_taxonomy_with_metrics()
        """
        print(f"\n=== TAXONOMY GENERATION SUMMARY ===")
        print(f"Model: {metrics['model']}")
        print(f"Input tokens: {metrics['input_tokens']:,}")
        print(f"Output tokens: {metrics['output_tokens']:,}")
        print(f"Total tokens: {metrics['total_tokens']:,}")
        print(f"Total cost: ${metrics['total_cost_usd']:.6f}")
        print(f"Retry attempts: {metrics.get('retry_attempts', 0)}")
        print(f"Cost per 1M input tokens: ${metrics['cost_per_1m_input_usd']:.2f}")
        print(f"Cost per 1M output tokens: ${metrics['cost_per_1m_output_usd']:.2f}")