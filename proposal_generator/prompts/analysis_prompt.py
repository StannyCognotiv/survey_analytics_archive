"""
Analysis prompt loader for Step 1 processing
Single responsibility: Load and provide the analysis prompt template
"""

from pathlib import Path


def load_analysis_prompt() -> str:
    """
    Single responsibility: Load the analysis prompt from text file
    Simplicity first: Basic file reading with error handling
    """
    prompt_file = Path(__file__).parent / "analysis_prompt.txt"
    
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            prompt_template = f.read()
        
        return prompt_template
        
    except Exception as e:
        raise FileNotFoundError(f"Cannot load analysis prompt: {e}")


def format_analysis_prompt(complete_formatted_survey_data: str) -> str:
    """
    Single responsibility: Format the analysis prompt with complete survey data
    Based on analysis_prompt.txt template requirements
    """
    prompt_template = load_analysis_prompt()
    
    # Replace template placeholder with complete formatted survey data
    formatted_prompt = prompt_template.replace(
        "{complete_formatted_survey_data}", complete_formatted_survey_data
    )
    
    return formatted_prompt


def load_topic_analysis_prompt() -> str:
    """
    Single responsibility: Load the topic analysis prompt from text file
    """
    prompt_file = Path(__file__).parent / "analysis_topic_prompt.txt"
    
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            prompt_template = f.read()
        
        return prompt_template
        
    except Exception as e:
        raise FileNotFoundError(f"Cannot load topic analysis prompt: {e}")


def format_topic_analysis_prompt(topic_formatted_data: str) -> str:
    """
    Single responsibility: Format the topic analysis prompt with topic data
    Based on analysis_topic_prompt.txt template requirements
    """
    prompt_template = load_topic_analysis_prompt()
    
    # Replace template placeholder with topic formatted data
    formatted_prompt = prompt_template.replace(
        "{topic_formatted_data}", topic_formatted_data
    )
    
    return formatted_prompt