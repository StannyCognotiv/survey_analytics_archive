"""
Profile prompt loader for Step 2 processing
Single responsibility: Load and provide the profile prompt template
"""

from pathlib import Path


def load_profile_prompt() -> str:
    """
    Single responsibility: Load the profile prompt from text file
    Simplicity first: Basic file reading with error handling
    """
    prompt_file = Path(__file__).parent / "profile_prompt.txt"
    
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            prompt_template = f.read()
        
        return prompt_template
        
    except Exception as e:
        raise FileNotFoundError(f"Cannot load profile prompt: {e}")


def format_profile_prompt(initial_analysis: str) -> str:
    """
    Single responsibility: Format the profile prompt with Step 1 analysis
    Based on profile_prompt.txt template requirements
    """
    prompt_template = load_profile_prompt()
    
    # Replace template placeholder with Step 1 analysis output
    formatted_prompt = prompt_template.replace(
        "{initial_analysis}", initial_analysis
    )
    
    return formatted_prompt