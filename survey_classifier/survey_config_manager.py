import os
import yaml
from typing import Dict, Any, Optional, Tuple
from pathlib import Path


class ConfigManager:
    """Manages configuration loading and validation for the Survey Classifier System"""
    
    def __init__(self, config_dir: Optional[str] = None):
        """
        Initialize the configuration manager
        
        Args:
            config_dir: Path to configuration directory. If None, uses default location.
        """
        if config_dir is None:
            # Default to config directory relative to this file
            self.config_dir = Path(__file__).parent / "config"
        else:
            self.config_dir = Path(config_dir)
        
        self._model_costs = None
        self._system_config = None
    
    def load_model_costs(self) -> Dict[str, Any]:
        """
        Load model costs from models.yaml
        
        Returns:
            Dictionary containing model costs by provider and model
            
        Raises:
            FileNotFoundError: If models.yaml doesn't exist
            ValueError: If models.yaml format is invalid
        """
        if self._model_costs is None:
            models_file = self.config_dir / "models.yaml"
            
            if not models_file.exists():
                raise FileNotFoundError(f"Model costs file not found: {models_file}")
            
            try:
                with open(models_file, 'r', encoding='utf-8') as f:
                    self._model_costs = yaml.safe_load(f)
                
                # Validate structure
                self._validate_model_costs(self._model_costs)
                
            except yaml.YAMLError as e:
                raise ValueError(f"Invalid YAML format in models.yaml: {e}")
        
        return self._model_costs
    
    def load_system_config(self) -> Dict[str, Any]:
        """
        Load system configuration from system.yaml
        
        Returns:
            Dictionary containing system configuration
            
        Raises:
            FileNotFoundError: If system.yaml doesn't exist
            ValueError: If system.yaml format is invalid
        """
        if self._system_config is None:
            system_file = self.config_dir / "system.yaml"
            
            if not system_file.exists():
                raise FileNotFoundError(f"System config file not found: {system_file}")
            
            try:
                with open(system_file, 'r', encoding='utf-8') as f:
                    self._system_config = yaml.safe_load(f)
                
                # Validate structure
                self._validate_system_config(self._system_config)
                
            except yaml.YAMLError as e:
                raise ValueError(f"Invalid YAML format in system.yaml: {e}")
        
        return self._system_config
    
    def get_model_cost(self, model_name: str, provider: str = "openai") -> Tuple[float, float]:
        """
        Get input and output costs for a specific model (per 1M tokens)
        
        Args:
            model_name: Name of the model (e.g., "gpt-4o-mini")
            provider: Provider name (default: "openai")
            
        Returns:
            Tuple of (input_cost_per_1M, output_cost_per_1M)
            
        Raises:
            KeyError: If model or provider not found
        """
        costs = self.load_model_costs()
        
        if provider not in costs:
            raise KeyError(f"Provider '{provider}' not found in model costs")
        
        if model_name not in costs[provider]:
            raise KeyError(f"Model '{model_name}' not found for provider '{provider}'")
        
        model_costs = costs[provider][model_name]
        return model_costs["input_cost"], model_costs["output_cost"]
    
    def get_default_models(self) -> Dict[str, str]:
        """
        Get default model configurations for different tasks
        
        Returns:
            Dictionary with default models for classification and taxonomy
        """
        config = self.load_system_config()
        return config["models"]["defaults"]
    
    def get_model_settings(self) -> Dict[str, Any]:
        """
        Get model-specific settings (temperature, response_format, etc.)
        
        Returns:
            Dictionary containing model settings
        """
        config = self.load_system_config()
        return config["models"]["settings"]
    
    def get_processing_config(self) -> Dict[str, Any]:
        """
        Get processing configuration (concurrent settings, PDF settings, etc.)
        
        Returns:
            Dictionary containing processing configuration
        """
        config = self.load_system_config()
        return config["processing"]
    
    def get_validation_config(self) -> Dict[str, Any]:
        """
        Get validation configuration (thresholds, rules, etc.)
        
        Returns:
            Dictionary containing validation configuration
        """
        config = self.load_system_config()
        return config["validation"]
    
    def get_model_config(self) -> Dict[str, Any]:
        """
        Get complete model configuration including defaults and settings
        
        Returns:
            Dictionary containing model configuration
        """
        config = self.load_system_config()
        return config["models"]
    
    def _validate_model_costs(self, costs: Dict[str, Any]) -> None:
        """Validate model costs structure"""
        for provider, models in costs.items():
            if not isinstance(models, dict):
                raise ValueError(f"Invalid structure for provider '{provider}': expected dict")
            
            for model_name, model_costs in models.items():
                if not isinstance(model_costs, dict):
                    raise ValueError(f"Invalid structure for model '{model_name}': expected dict")
                
                required_keys = ["input_cost", "output_cost"]
                for key in required_keys:
                    if key not in model_costs:
                        raise ValueError(f"Missing '{key}' for model '{model_name}' in provider '{provider}'")
                    
                    if not isinstance(model_costs[key], (int, float)):
                        raise ValueError(f"Invalid '{key}' value for model '{model_name}': expected number")
    
    def _validate_system_config(self, config: Dict[str, Any]) -> None:
        """Validate system configuration structure"""
        required_sections = ["models", "processing", "validation"]
        for section in required_sections:
            if section not in config:
                raise ValueError(f"Missing required section '{section}' in system config")
        
        # Validate models section
        models = config["models"]
        if "defaults" not in models or "settings" not in models:
            raise ValueError("Models section must contain 'defaults' and 'settings'")
        
        # Validate defaults
        defaults = models["defaults"]
        required_defaults = ["classification", "taxonomy"]
        for default in required_defaults:
            if default not in defaults:
                raise ValueError(f"Missing default model for '{default}'")
    
    def reload_configs(self) -> None:
        """Force reload of all configuration files"""
        self._model_costs = None
        self._system_config = None


# Global configuration manager instance
config_manager = ConfigManager()