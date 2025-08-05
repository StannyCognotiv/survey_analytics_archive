"""
Proposal prompt loader for Step 3 processing
Single responsibility: Load and provide the proposal prompt template
"""

from pathlib import Path


def load_proposal_prompt() -> str:
    """
    Single responsibility: Load the proposal prompt from text file
    Simplicity first: Basic file reading with error handling
    """
    prompt_file = Path(__file__).parent / "proposal_prompt.txt"
    
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            prompt_template = f.read()
        
        return prompt_template
        
    except Exception as e:
        raise FileNotFoundError(f"Cannot load proposal prompt: {e}")


def format_proposal_prompt(analysis_data: str, profile_data: str) -> str:
    """
    Single responsibility: Format the proposal prompt with Step 1 & 2 data
    Based on proposal_prompt.txt template requirements
    """
    prompt_template = load_proposal_prompt()
    
    # Replace template placeholders with previous steps' outputs
    formatted_prompt = prompt_template.replace(
        "{analysis_data}", analysis_data
    ).replace(
        "{profile_data}", profile_data
    )
    
    return formatted_prompt