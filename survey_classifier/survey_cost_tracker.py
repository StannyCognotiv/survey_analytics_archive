import time
from typing import Dict, Any, Optional
from .survey_config_manager import config_manager


class CostTracker:
    """Tracks and calculates costs for LLM operations using 1M token pricing"""
    
    def __init__(self, model_name: str, provider: str = "openai"):
        """
        Initialize cost tracker for a specific model
        
        Args:
            model_name: Name of the model (e.g., "gpt-4o-mini")
            provider: Provider name (default: "openai")
        """
        self.model_name = model_name
        self.provider = provider
        
        # Get costs per 1M tokens
        self.input_cost_per_1m, self.output_cost_per_1m = config_manager.get_model_cost(
            model_name, provider
        )
    
    def calculate_cost(self, input_tokens: int, output_tokens: int) -> Dict[str, Any]:
        """
        Calculate cost for given token usage
        
        Args:
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens generated
            
        Returns:
            Dictionary containing cost breakdown and metrics
        """
        # Convert to 1M token units for calculation
        input_cost = (input_tokens / 1_000_000) * self.input_cost_per_1m
        output_cost = (output_tokens / 1_000_000) * self.output_cost_per_1m
        total_cost = input_cost + output_cost
        
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_cost_usd": input_cost,
            "output_cost_usd": output_cost,
            "total_cost_usd": total_cost,
            "model": self.model_name,
            "provider": self.provider,
            "cost_per_1m_input_usd": self.input_cost_per_1m,
            "cost_per_1m_output_usd": self.output_cost_per_1m
        }
    
    def get_model_costs(self) -> Dict[str, float]:
        """
        Get the per-1M-token costs for this model
        
        Returns:
            Dictionary with input and output costs per 1M tokens
        """
        return {
            "input_cost_per_1m": self.input_cost_per_1m,
            "output_cost_per_1m": self.output_cost_per_1m
        }


class MetricsAggregator:
    """Helper class to aggregate metrics across batch operations"""
    
    def __init__(self, model_name: str, total_questions: int, **kwargs):
        """
        Initialize metrics aggregator
        
        Args:
            model_name: Name of the model being used
            total_questions: Total number of questions to process
            **kwargs: Additional parameters to include in final metrics
        """
        self.model_name = model_name
        self.total_questions = total_questions
        self.start_time = time.time()
        
        # Core metrics
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.errors = 0
        self.total_retries = 0
        self.completed = 0
        
        # Store additional params
        self.additional_params = kwargs
        
        # Initialize cost tracker
        self.cost_tracker = CostTracker(model_name)
    
    def add_result(self, result: Dict[str, Any], metrics: Dict[str, Any]):
        """
        Add a single result and its metrics to the aggregation
        
        Args:
            result: The processing result
            metrics: The metrics from processing this result
        """
        self.total_input_tokens += metrics.get("input_tokens", 0)
        self.total_output_tokens += metrics.get("output_tokens", 0)
        self.total_cost += metrics.get("total_cost_usd", 0.0)
        self.total_retries += metrics.get("retry_attempts", 0)
        self.completed += 1
        
        if "error" in result:
            self.errors += 1
    
    def get_final_metrics(self) -> Dict[str, Any]:
        """
        Get the final aggregated metrics dictionary
        
        Returns:
            Complete metrics dictionary
        """
        processing_time = time.time() - self.start_time
        
        # Get model cost information
        model_costs = self.cost_tracker.get_model_costs()
        
        metrics = {
            "total_questions": self.total_questions,
            "successful_tags": self.total_questions - self.errors,
            "errors": self.errors,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost_usd": self.total_cost,
            "average_cost_per_question": self.total_cost / self.total_questions if self.total_questions else 0,
            "total_retry_attempts": self.total_retries,
            "average_retries_per_question": self.total_retries / self.total_questions if self.total_questions else 0,
            "model": self.model_name,
            "processing_time_seconds": processing_time,
            "cost_per_1m_input_usd": model_costs["input_cost_per_1m"],
            "cost_per_1m_output_usd": model_costs["output_cost_per_1m"]
        }
        
        # Add any additional parameters
        metrics.update(self.additional_params)
        
        return metrics
    
    def print_cost_summary(self, operation_type: str = "PROCESSING"):
        """
        Print a formatted cost summary
        
        Args:
            operation_type: Type of operation for the summary title
        """
        metrics = self.get_final_metrics()
        
        print(f"\n=== {operation_type} SUMMARY ===")
        print(f"Model: {metrics['model']}")
        print(f"Total questions: {metrics['total_questions']}")
        print(f"Successful: {metrics['successful_tags']}")
        print(f"Errors: {metrics['errors']}")
        print(f"Total retries: {metrics.get('total_retry_attempts', 0)}")
        print(f"Avg retries per question: {metrics.get('average_retries_per_question', 0):.2f}")
        print(f"Input tokens: {metrics.get('total_input_tokens', 0):,}")
        print(f"Output tokens: {metrics.get('total_output_tokens', 0):,}")
        print(f"Total tokens: {metrics.get('total_tokens', 0):,}")
        print(f"Total cost: ${metrics['total_cost_usd']:.6f}")
        print(f"Average cost per question: ${metrics['average_cost_per_question']:.6f}")
        print(f"Cost per 1M input tokens: ${metrics['cost_per_1m_input_usd']:.2f}")
        print(f"Cost per 1M output tokens: ${metrics['cost_per_1m_output_usd']:.2f}")
        
        # Additional info for concurrent processing
        if 'processing_time_seconds' in metrics:
            print(f"Processing time: {metrics['processing_time_seconds']:.1f}s")
        if 'max_workers' in metrics:
            print(f"Max workers: {metrics['max_workers']}")
        if 'max_retries' in metrics:
            print(f"Max retries per question: {metrics['max_retries']}")


def create_cost_tracker(model_name: str, provider: str = "openai") -> CostTracker:
    """
    Factory function to create a cost tracker
    
    Args:
        model_name: Name of the model
        provider: Provider name (default: "openai")
        
    Returns:
        Configured CostTracker instance
    """
    return CostTracker(model_name, provider)