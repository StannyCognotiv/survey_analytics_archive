import json
import os
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from .classification_data_models import SurveyResponse, HierarchicalTaxonomyEntry, SurveyMetadata, QuestionMetadata
from .survey_config_manager import config_manager


def load_questions(file_path: str) -> List[Dict[str, Any]]:
    """
    Load questions from a JSON file, removing topic/subtopic but keeping solution info
    
    Args:
        file_path: Path to the questions file
        
    Returns:
        List of questions without topic/subtopic information
        
    Raises:
        FileNotFoundError: If questions file doesn't exist
        ValueError: If file format is invalid
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Questions file not found: {file_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in questions file: {e}")
    
    questions = []
    
    # Handle different input formats
    if isinstance(data, dict) and 'questions' in data:
        # Standard format with 'questions' key
        raw_questions = data['questions']
    elif isinstance(data, list):
        # Direct list of questions
        raw_questions = data
    else:
        raise ValueError("Invalid file format. Expected JSON with 'questions' key or a list of questions.")
    
    for q in raw_questions:
        # Remove topic and subtopic to avoid bias, but keep solution information
        clean_question = {
            'question_id': q.get('question_id'),
            'format': q.get('format'),
            'question_body': q.get('question_body'),
        }
        
        # Add format-specific fields including correct answer
        if 'options' in q:
            clean_question['options'] = q['options']
        if 'correct_answer' in q:
            clean_question['correct_answer'] = q['correct_answer']
        
        questions.append(clean_question)
    
    return questions


def load_taxonomy(taxonomy_path: str) -> List[str]:
    """
    Load taxonomy from taxonomy generation file
    
    Args:
        taxonomy_path: Path to taxonomy generation JSON results file
        
    Returns:
        List of category names (single-level taxonomy)
        
    Raises:
        FileNotFoundError: If taxonomy results file doesn't exist
        KeyError: If required taxonomy data is missing
        ValueError: If taxonomy format is invalid
    """
    try:
        with open(taxonomy_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Taxonomy results file not found: {taxonomy_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in taxonomy results file: {e}")
    
    # Extract taxonomy from different possible taxonomy generation output formats
    taxonomy = None
    
    # Format 1: Tagging-ready format (saved with save_taxonomy_results_for_tagging)
    if 'tagging_ready' in data and 'taxonomy' in data['tagging_ready']:
        taxonomy = data['tagging_ready']['taxonomy']
    
    # Format 2: Direct taxonomy_result format
    elif 'taxonomy_result' in data and 'taxonomy' in data['taxonomy_result']:
        taxonomy = data['taxonomy_result']['taxonomy']
    
    # Format 3: Direct taxonomy key
    elif 'taxonomy' in data:
        taxonomy = data['taxonomy']
    
    # Format 4: Nested in results
    elif 'results' in data and 'taxonomy' in data['results']:
        taxonomy = data['results']['taxonomy']
    
    if taxonomy is None:
        raise KeyError("Taxonomy data not found in results. Expected 'taxonomy' key in one of the supported formats.")
    
    # Handle both old two-level format and new single-level format
    if isinstance(taxonomy, dict):
        # Convert old two-level format to single-level list
        categories = []
        for topic, subtopics in taxonomy.items():
            categories.append(topic)
            if isinstance(subtopics, list):
                categories.extend(subtopics)
        taxonomy = list(set(categories))  # Remove duplicates
        print(f"✓ Converted two-level taxonomy to single-level taxonomy with {len(taxonomy)} categories")
    elif isinstance(taxonomy, list):
        # Already single-level format
        print(f"✓ Successfully loaded single-level taxonomy with {len(taxonomy)} categories from {taxonomy_path}")
    else:
        raise ValueError(f"Invalid taxonomy format. Expected list or dict, got {type(taxonomy)}")
    
    return taxonomy




def save_results(
    results: List[Dict[str, Any]], 
    metrics: Dict[str, Any], 
    filepath: str,
    operation_type: str = "processing"
) -> str:
    """
    Save processing results and metrics to JSON file
    
    Args:
        results: Processing results
        metrics: Aggregate metrics
        filepath: Path to save the JSON file
        operation_type: Type of operation (for metadata)
        
    Returns:
        Path to the saved file
    """
    combined_results = {
        "operation_type": operation_type,
        "results": results,
        "aggregate_metrics": metrics,
        "timestamp": __import__('datetime').datetime.now().isoformat()
    }
    
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(combined_results, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Results saved to: {filepath}")
        return filepath
        
    except Exception as e:
        raise IOError(f"Failed to save results: {e}")


def save_taxonomy_results_for_tagging(
    taxonomy_result: Dict[str, Any],
    metrics: Dict[str, Any],
    questions_metadata: Dict[str, Any],
    output_path: str
) -> str:
    """
    Save taxonomy generation results in optimal format for question tagging
    
    Args:
        taxonomy_result: Result from taxonomy generator
        metrics: Metrics from taxonomy generation
        questions_metadata: Metadata about the questions used
        output_path: Path to save the taxonomy results file
        
    Returns:
        Path to the saved file
    """
    # Create standardized taxonomy output format for question tagging
    taxonomy_output = {
        "generation_info": {
            "generation_timestamp": __import__('datetime').datetime.now().isoformat(),
            "model_used": taxonomy_result.get("model_used", "unknown"),
            "generation_status": "success" if "taxonomy" in taxonomy_result else "error",
            "questions_metadata": questions_metadata
        },
        "taxonomy_result": {
            "taxonomy": taxonomy_result.get("taxonomy", {}),
            "validation": taxonomy_result.get("validation", {}),
            "model_used": taxonomy_result.get("model_used", "unknown"),
            "raw_response": taxonomy_result.get("raw_response", ""),
            "retry_info": taxonomy_result.get("retry_info", {})
        },
        "generation_metrics": {
            "input_tokens": metrics.get("input_tokens", 0),
            "output_tokens": metrics.get("output_tokens", 0),
            "total_tokens": metrics.get("total_tokens", 0),
            "total_cost_usd": metrics.get("total_cost_usd", 0.0),
            "retry_attempts": metrics.get("retry_attempts", 0),
            "model": metrics.get("model", "unknown"),
            "cost_per_1m_input_usd": metrics.get("cost_per_1m_input_usd", 0.0),
            "cost_per_1m_output_usd": metrics.get("cost_per_1m_output_usd", 0.0)
        },
        "classification_ready": {
            "taxonomy": taxonomy_result.get("taxonomy", {}),
            "ready_for_classification": bool(taxonomy_result.get("taxonomy"))
        }
    }
    
    # Validate that we have a usable taxonomy
    taxonomy = taxonomy_result.get("taxonomy", {})
    if not taxonomy:
        print("⚠️  Warning: No taxonomy found in results. Response classification will not be possible.")
        taxonomy_output["classification_ready"]["ready_for_classification"] = False
    else:
        # Quick validation
        total_topics = len(taxonomy)
        total_subtopics = sum(len(subtopics) for subtopics in taxonomy.values())
        
        taxonomy_output["classification_ready"]["taxonomy_stats"] = {
            "total_topics": total_topics,
            "total_subtopics": total_subtopics,
            "topics": list(taxonomy.keys())
        }
        
        print(f"✓ Taxonomy ready for classification: {total_topics} topics, {total_subtopics} subtopics")
    
    # Save to file
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(taxonomy_output, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Taxonomy results saved to: {output_path}")
        print(f"✓ Ready for question tagging: {taxonomy_output['tagging_ready']['ready_for_tagging']}")
        
        return output_path
        
    except Exception as e:
        raise IOError(f"Failed to save taxonomy results: {e}")


def ensure_directory_exists(filepath: str) -> None:
    """
    Ensure the directory for a file path exists
    
    Args:
        filepath: Path to a file
    """
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


# =============================================================================
# SURVEY CSV PROCESSING FUNCTIONS
# =============================================================================

def load_survey_responses(
    json_path: str,
    debug_config: Dict[str, Any] = None
) -> Dict[str, List[SurveyResponse]]:
    """
    Load survey responses from JSON file with stakeholder-grouped structure
    
    Args:
        json_path: Path to JSON file containing survey data
        debug_config: Optional debug configuration for filtering
        
    Returns:
        Dictionary mapping survey questions to lists of SurveyResponse objects
        
    Raises:
        FileNotFoundError: If JSON file doesn't exist
        ValueError: If JSON format is invalid or required fields are missing
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format: {e}")
    
    # Validate required structure
    if 'questions' not in data:
        raise ValueError("JSON file must contain 'questions' key")
    
    # Initialize debug settings
    debug_enabled = debug_config and debug_config.get('enabled', False)
    
    # Display comprehensive debug status if enabled
    if debug_enabled:
        print(f"🐛 Debug mode: ENABLED")
        if debug_config.get('max_questions'):
            print(f"   📊 Max questions: {debug_config['max_questions']}")
        if debug_config.get('max_responses_per_stakeholder'):
            print(f"   👥 Max responses per stakeholder: {debug_config['max_responses_per_stakeholder']}")
        if debug_config.get('stakeholder_filter'):
            print(f"   🎯 Stakeholder filter: {debug_config['stakeholder_filter']}")
        if debug_config.get('random_seed') is not None:
            print(f"   🎲 Random seed: {debug_config['random_seed']}")
    
    # Set random seed if configured
    if debug_enabled and debug_config.get('random_seed') is not None:
        import random
        random.seed(debug_config['random_seed'])
    
    # Apply debug question limiting
    if debug_enabled and debug_config.get('max_questions'):
        max_questions = debug_config['max_questions']
        questions_to_process = data['questions'][:max_questions]
        print(f"🐛 Debug mode: Processing {len(questions_to_process)}/{len(data['questions'])} questions")
        data['questions'] = questions_to_process
    
    survey_responses = {}
    
    for question_data in data['questions']:
        # Extract question metadata
        question_id = question_data.get('question_id', '')
        question_text = question_data.get('question_text', '')
        question_topic = question_data.get('question_topic', '')
        question_sub_topic = question_data.get('question_sub_topic', '')
        
        if not question_text:
            print(f"Warning: Question {question_id} has no question_text, skipping")
            continue
            
        # Extract responses from all stakeholder groups
        responses = []
        stakeholder_responses = question_data.get('responses', {})
        
        for stakeholder_type, stakeholder_data in stakeholder_responses.items():
            # Apply debug stakeholder filtering
            if debug_enabled:
                stakeholder_filter = debug_config.get('stakeholder_filter', [])
                if stakeholder_filter and stakeholder_type not in stakeholder_filter:
                    print(f"🐛 Debug mode: Skipping stakeholder '{stakeholder_type}' (not in filter)")
                    continue
            
            if not isinstance(stakeholder_data, list):
                print(f"Warning: Invalid format for stakeholder {stakeholder_type} in question {question_id}")
                continue
            
            # Collect responses for this stakeholder
            stakeholder_responses_list = []
            for response_item in stakeholder_data:
                if not isinstance(response_item, dict):
                    continue
                    
                profile_id = response_item.get('profile_id', '')
                user_choice = response_item.get('user_choice', '')
                
                if user_choice and user_choice.strip():
                    response = SurveyResponse(
                        response_id=f"{question_id}_{stakeholder_type}_{profile_id}",
                        question_text=question_text,
                        response_text=user_choice.strip(),
                        source_column=question_id,  # Use question_id as source for backward compatibility
                        stakeholder_type=stakeholder_type
                    )
                    stakeholder_responses_list.append(response)
            
            # Apply debug response limiting per stakeholder
            if debug_enabled and debug_config.get('max_responses_per_stakeholder'):
                max_responses = debug_config['max_responses_per_stakeholder']
                if len(stakeholder_responses_list) > max_responses:
                    import random
                    stakeholder_responses_list = random.sample(stakeholder_responses_list, max_responses)
                    print(f"🐛 Debug mode: Limited {stakeholder_type} responses to {max_responses} for question: {question_text[:50]}...")
            
            # Add stakeholder responses to the overall list
            responses.extend(stakeholder_responses_list)
        
        survey_responses[question_text] = responses
        print(f"✓ Loaded {len(responses)} responses for: {question_text[:60]}...")
    
    return survey_responses


def load_survey_metadata(json_path: str) -> SurveyMetadata:
    """
    Load survey metadata from JSON file
    
    Args:
        json_path: Path to JSON file containing survey data
        
    Returns:
        SurveyMetadata object containing survey metadata
        
    Raises:
        FileNotFoundError: If JSON file doesn't exist
        ValueError: If JSON format is invalid or metadata is missing
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format: {e}")
    
    # Extract metadata
    if 'metadata' not in data:
        raise ValueError("JSON file must contain 'metadata' key")
    
    metadata_dict = data['metadata']
    
    # Create SurveyMetadata object
    metadata = SurveyMetadata(
        survey_id=metadata_dict.get('survey_id', ''),
        university_id=metadata_dict.get('university_id', ''),
        total_open_questions=metadata_dict.get('total_open_questions', 0),
        total_qualitative_responses=metadata_dict.get('total_qualitative_responses', 0),
        collection_period=metadata_dict.get('collection_period', {}),
        stakeholder_distribution=metadata_dict.get('stakeholder_distribution', {}),
        questions_by_pillar=metadata_dict.get('questions_by_pillar', {})
    )
    
    return metadata




def save_cost_summary(
    overall_metrics: Dict[str, Any],
    taxonomy_costs: Dict[str, Dict[str, Any]],
    classification_costs: Dict[str, Dict[str, Any]],
    output_path: str
) -> str:
    """
    Save comprehensive cost summary with breakdown by operation type
    
    Args:
        overall_metrics: Overall pipeline metrics
        taxonomy_costs: Taxonomy generation costs by question
        classification_costs: Classification costs by question
        output_path: Path to save cost summary JSON
        
    Returns:
        Path to saved cost summary file
    """
    cost_summary = {
        "timestamp": __import__('datetime').datetime.now().isoformat(),
        "total_costs": {
            "total_cost_usd": overall_metrics.get("total_cost_usd", 0.0),
            "taxonomy_generation_cost_usd": overall_metrics.get("taxonomy_generation_cost", 0.0),
            "classification_cost_usd": overall_metrics.get("classification_cost", 0.0),
            "validation_cost_usd": overall_metrics.get("validation_cost", 0.0)
        },
        "cost_breakdown_by_question": {},
        "aggregate_statistics": {
            "total_questions": overall_metrics.get("total_surveys", 0),
            "total_responses": overall_metrics.get("total_responses", 0),
            "average_cost_per_question": 0.0,
            "average_cost_per_response": 0.0,
            "total_tokens": 0,
            "total_processing_time_seconds": overall_metrics.get("total_processing_time", 0.0)
        }
    }
    
    total_tokens = 0
    
    # Process each question's costs
    all_questions = set(taxonomy_costs.keys()) | set(classification_costs.keys())
    for question in all_questions:
        # Get taxonomy and classification data
        taxonomy_data = taxonomy_costs.get(question, {})
        classification_data = classification_costs.get(question, {})
        
        # Extract costs
        taxonomy_cost = taxonomy_data.get("total_cost_usd", 0.0)
        classification_cost = classification_data.get("total_cost_usd", 0.0)
        validation_cost = classification_data.get("validation_cost_usd", 0.0)
        
        # Build classification section with separate validation info
        classification_section = {
            "total_cost_usd": classification_cost,
            "validation_cost_usd": validation_cost,
            "total_tokens": classification_data.get("total_tokens", 0),
            "input_tokens": classification_data.get("input_tokens", 0),
            "output_tokens": classification_data.get("output_tokens", 0),
            "classification_calls": classification_data.get("classification_calls", 0),
            "model": classification_data.get("model", "unknown")
        }
        
        # Build validation section
        validation_section = {
            "total_cost_usd": validation_cost,
            "validation_calls": classification_data.get("validation_calls", 0),
            "model": classification_data.get("model", "unknown")
        }
        
        question_cost_data = {
            "taxonomy_generation": taxonomy_data,
            "classification": classification_section,
            "validation": validation_section,
            "total_question_cost": taxonomy_cost + classification_cost + validation_cost
        }
        
        # Add token counts
        question_tokens = (
            taxonomy_data.get("total_tokens", 0) +
            classification_data.get("total_tokens", 0)
        )
        total_tokens += question_tokens
        question_cost_data["total_tokens"] = question_tokens
        
        cost_summary["cost_breakdown_by_question"][question] = question_cost_data
    
    # Calculate averages
    total_cost = cost_summary["total_costs"]["total_cost_usd"]
    total_questions = cost_summary["aggregate_statistics"]["total_questions"]
    total_responses = cost_summary["aggregate_statistics"]["total_responses"]
    
    if total_questions > 0:
        cost_summary["aggregate_statistics"]["average_cost_per_question"] = total_cost / total_questions
    if total_responses > 0:
        cost_summary["aggregate_statistics"]["average_cost_per_response"] = total_cost / total_responses
    
    cost_summary["aggregate_statistics"]["total_tokens"] = total_tokens
    
    # Save cost summary
    ensure_directory_exists(output_path)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(cost_summary, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Cost summary saved to: {output_path}")
    print(f"✓ Total cost: ${total_cost:.4f} | Avg per question: ${cost_summary['aggregate_statistics']['average_cost_per_question']:.4f}")
    
    return output_path


def save_detailed_cost_breakdown(
    operation_type: str,
    question: str, 
    detailed_metrics: List[Dict[str, Any]],
    aggregate_metrics: Dict[str, Any],
    output_path: str
) -> str:
    """
    Save detailed cost breakdown for a specific operation (taxonomy/classification)
    
    Args:
        operation_type: "taxonomy" or "classification"
        question: Survey question being processed
        detailed_metrics: List of individual operation metrics
        aggregate_metrics: Aggregated metrics for the operation
        output_path: Path to save detailed breakdown JSON
        
    Returns:
        Path to saved detailed breakdown file
    """
    breakdown = {
        "timestamp": __import__('datetime').datetime.now().isoformat(),
        "operation_type": operation_type,
        "question": question,
        "aggregate_metrics": aggregate_metrics,
        "individual_operations": detailed_metrics,
        "cost_analysis": {
            "total_operations": len(detailed_metrics),
            "total_cost_usd": aggregate_metrics.get("total_cost_usd", 0.0),
            "average_cost_per_operation": 0.0,
            "cost_distribution": {
                "min_cost": float('inf'),
                "max_cost": 0.0,
                "median_cost": 0.0
            }
        }
    }
    
    # Calculate cost distribution
    if detailed_metrics:
        costs = [m.get("total_cost_usd", 0.0) for m in detailed_metrics]
        costs = [c for c in costs if c > 0]  # Filter out zero costs
        
        if costs:
            breakdown["cost_analysis"]["average_cost_per_operation"] = sum(costs) / len(costs)
            breakdown["cost_analysis"]["cost_distribution"]["min_cost"] = min(costs)
            breakdown["cost_analysis"]["cost_distribution"]["max_cost"] = max(costs)
            
            # Calculate median
            sorted_costs = sorted(costs)
            n = len(sorted_costs)
            if n % 2 == 0:
                breakdown["cost_analysis"]["cost_distribution"]["median_cost"] = (sorted_costs[n//2-1] + sorted_costs[n//2]) / 2
            else:
                breakdown["cost_analysis"]["cost_distribution"]["median_cost"] = sorted_costs[n//2]
    
    # Save detailed breakdown
    ensure_directory_exists(output_path)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(breakdown, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Detailed {operation_type} cost breakdown saved to: {output_path}")
    
    return output_path


def save_classification_summary(
    classification_results: Dict[str, List[Dict[str, Any]]],
    output_path: str,
    survey_metadata: SurveyMetadata = None,
    json_input_path: str = None
) -> str:
    """
    Save classification summary with stakeholder-level analysis
    
    Args:
        classification_results: Classification results keyed by survey question
        output_path: Path to save summary JSON
        survey_metadata: Survey metadata object (optional, will load from json_input_path if not provided)
        json_input_path: Path to original JSON input (used to extract metadata if survey_metadata not provided)
        
    Returns:
        Path to saved summary file
    """
    current_timestamp = __import__('datetime').datetime.now().isoformat()
    
    # Load metadata if not provided
    if survey_metadata is None and json_input_path:
        try:
            survey_metadata = load_survey_metadata(json_input_path)
        except Exception as e:
            print(f"Warning: Could not load metadata from {json_input_path}: {e}")
            survey_metadata = None
    
    # Extract question metadata from original JSON if available
    question_metadata_map = {}
    if json_input_path:
        try:
            with open(json_input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for question_data in data.get('questions', []):
                question_text = question_data.get('question_text', '')
                if question_text:
                    question_metadata_map[question_text] = {
                        'original_question_id': question_data.get('question_id', ''),
                        'question_topic': question_data.get('question_topic', ''),
                        'question_sub_topic': question_data.get('question_sub_topic', '')
                    }
        except Exception as e:
            print(f"Warning: Could not extract question metadata: {e}")
    
    # Build survey questions with stakeholder analysis
    survey_questions = []
    
    for question_index, (question, results) in enumerate(classification_results.items(), 1):
        # Extract question metadata
        q_meta = question_metadata_map.get(question, {})
        
        # Group results by stakeholder type
        stakeholder_groups = {}
        for result in results:
            stakeholder_type = result.get('stakeholder_type', 'unknown')
            if stakeholder_type not in stakeholder_groups:
                stakeholder_groups[stakeholder_type] = []
            stakeholder_groups[stakeholder_type].append(result)
        
        # Calculate total responses
        total_responses = len(results)
        
        # Build stakeholder analysis
        stakeholder_analysis = {}
        for stakeholder_type, stakeholder_results in stakeholder_groups.items():
            # Build tier1 and tier2 distributions for this stakeholder
            tier1_distribution = {}
            tier2_distribution = {}
            tier2_to_tier1_map = {}
            
            for result in stakeholder_results:
                if 'categories' in result:
                    for cat_data in result['categories']:
                        # Handle both CategoryAssignment objects and dictionaries
                        if hasattr(cat_data, 'tier1'):
                            tier1 = cat_data.tier1
                            tier2 = cat_data.tier2
                        else:
                            tier1 = cat_data.get('tier1', cat_data.get('category', 'Unknown'))
                            tier2 = cat_data.get('tier2', cat_data.get('category', 'Unknown'))
                        
                        # Map tier2 to tier1
                        tier2_to_tier1_map[tier2] = tier1
                        
                        # Count categories
                        tier1_distribution[tier1] = tier1_distribution.get(tier1, 0) + 1
                        tier2_distribution[tier2] = tier2_distribution.get(tier2, 0) + 1
            
            # Build tier2_detailed array with percentage calculation
            tier2_detailed = []
            stakeholder_total = len(stakeholder_results)
            for tier2_category, count in tier2_distribution.items():
                tier1_group = tier2_to_tier1_map.get(tier2_category, 'Unknown')
                tier2_detailed.append({
                    "category_name": tier2_category,
                    "count": count,
                    "tier1_group": tier1_group
                })
            
            # Sort by count descending
            tier2_detailed.sort(key=lambda x: x["count"], reverse=True)
            
            # Create stakeholder analysis entry
            stakeholder_analysis[stakeholder_type] = {
                "total_responses": stakeholder_total,
                "tier1_summary": tier1_distribution,
                "tier2_detailed": tier2_detailed
            }
        
        # Build question object
        question_obj = {
            "question_id": q_meta.get('original_question_id', f'q{question_index}'),
            "question_topic": q_meta.get('question_topic', ''),
            "question_sub_topic": q_meta.get('question_sub_topic', ''),
            "question_text": question,
            "total_responses": total_responses,
            "stakeholder_analysis": stakeholder_analysis
        }
        
        survey_questions.append(question_obj)
    
    # Extract cost information if available in classification results
    classification_cost_summary = {}
    per_question_classification_costs = {}

    # Try to extract cost information from classification results
    total_classification_cost = 0.0
    total_responses_processed = 0
    total_api_calls = 0

    for question, results_list in classification_results.items():
        if not results_list:
            continue
        
        # Count responses and extract basic metrics
        question_responses = len(results_list)
        successful_classifications = sum(1 for r in results_list if not r.get('error'))
        human_review_needed = sum(1 for r in results_list if r.get('needs_human_review', False))
        
        # Try to extract cost information if available in the first result
        # Note: In current implementation, individual costs may not be available per response
        # This provides a framework for when detailed cost tracking is added
        per_question_classification_costs[question] = {
            "responses_processed": question_responses,
            "successful_classifications": successful_classifications,
            "human_review_needed": human_review_needed,
            "average_confidence": 0.0,  # Can be calculated from categories if needed
            "retry_attempts": 0  # Sum from individual results if available
        }
        
        total_responses_processed += question_responses
        total_api_calls += question_responses

    classification_cost_summary = {
        "total_responses_processed": total_responses_processed,
        "total_api_calls": total_api_calls,
        "total_questions": len(classification_results)
    }
    
    # Build final output structure matching sample_output.json
    output_structure = {
        "metadata": {
            "created_date": current_timestamp,
            "description": "Unified survey data with stakeholder-specific thematic analysis",
            "total_questions": len(classification_results),
            "total_qualitative_responses": sum(len(results) for results in classification_results.values())
        },
        "survey_questions": survey_questions,
        "classification_cost_summary": classification_cost_summary,
        "per_question_classification_costs": per_question_classification_costs
    }
    
    # Add survey metadata if available
    if survey_metadata:
        output_structure["metadata"].update({
            "survey_id": survey_metadata.survey_id,
            "university_id": survey_metadata.university_id,
            "collection_period": survey_metadata.collection_period,
            "stakeholder_distribution": survey_metadata.stakeholder_distribution,
            "questions_by_pillar": survey_metadata.questions_by_pillar
        })
    
    # Save summary
    ensure_directory_exists(output_path)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_structure, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Stakeholder classification summary saved to: {output_path}")
    print(f"✓ Format: Stakeholder-level analysis with tier1/tier2 breakdown")
    print(f"✓ Questions: {len(survey_questions)} | Total responses: {output_structure['metadata']['total_qualitative_responses']}")
    
    return output_path


def save_comprehensive_json_collection(
    survey_results: Dict[str, Any],
    config: Dict[str, Any],
    output_path: str
) -> str:
    """
    Save comprehensive JSON collection with all questions, responses, and classifications
    
    Args:
        survey_results: Full survey results from orchestrate_survey_full_pipeline
        config: Runtime configuration
        output_path: Path to save comprehensive JSON collection
        
    Returns:
        Path to saved collection file
    """
    collection = {
        "run_metadata": {
            "timestamp": __import__('datetime').datetime.now().isoformat(),
            "config_mode": config.get('mode', 'unknown'),
            "input_csv": config.get('input_files', {}).get('responses_csv', 'unknown'),
            "confidence_threshold": config.get('settings', {}).get('confidence_threshold', 0.6),
            "sample_size": config.get('settings', {}).get('sample_size', 200),
            "total_questions": survey_results['aggregate_metrics']['total_surveys'],
            "total_responses": survey_results['aggregate_metrics']['total_responses'],
            "total_cost_usd": survey_results['aggregate_metrics']['total_cost_usd'],
            "processing_time_seconds": survey_results['aggregate_metrics']['total_processing_time']
        },
        "questions": {}
    }
    
    # Process each question and its responses
    classification_results = survey_results.get('classification_results', {})
    final_taxonomies = survey_results.get('final_taxonomies', {})
    
    for question, responses in classification_results.items():
        question_data = {
            "question_metadata": {
                "total_responses": len(responses),
                "human_review_needed": sum(1 for r in responses if r.get('needs_human_review', False)),
                "taxonomy_info": final_taxonomies.get(question, {})
            },
            "responses": {}
        }
        
        # Process each response
        for response in responses:
            response_id = response.get('response_id', 'unknown')
            
            # Create classification in clean prompt format
            classification_data = {
                "categories": [],
                "needs_human_review": response.get('needs_human_review', False),
                "review_reason": response.get('review_reason', None),
                "taxonomy_version": response.get('taxonomy_version', '1.0')
            }
            
            if 'categories' in response:
                for cat_data in response['categories']:
                    # Handle both CategoryAssignment objects and dictionaries
                    if hasattr(cat_data, 'tier1'):
                        # CategoryAssignment object
                        category_entry = {
                            "tier1": cat_data.tier1,
                            "tier2": cat_data.tier2,
                            "confidence": cat_data.confidence,
                            "rationale": getattr(cat_data, 'rationale', 'Classified by system')
                        }
                    else:
                        # Dictionary format (fallback)
                        category_entry = {
                            "tier1": cat_data.get('tier1', cat_data.get('category', 'Unknown')),
                            "tier2": cat_data.get('tier2', cat_data.get('category', 'Unknown')),
                            "confidence": cat_data.get('confidence', 0.0),
                            "rationale": cat_data.get('rationale', 'Classified by system')
                        }
                    
                    classification_data["categories"].append(category_entry)
            
            response_data = {
                "response_text": response.get('response_text', ''),
                "classification": classification_data,  # Clean prompt format
                "source_column": response.get('source_column', ''),
                "error": response.get('error') if 'error' in response else None
            }
            
            # Add verification details if available
            if 'verification_details' in response:
                verification = response['verification_details']
                response_data["verification_details"] = {
                    "taxonomy_updated": verification.get('taxonomy_updated', False),
                    "new_categories_added": verification.get('new_categories_added', []),
                    "validation_cost_usd": verification.get('cost_usd', 0.0),
                    "validation_model": verification.get('model', 'unknown')
                }
            
            question_data["responses"][response_id] = response_data
        
        collection["questions"][question] = question_data
    
    # Save collection
    ensure_directory_exists(output_path)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(collection, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Comprehensive JSON collection saved to: {output_path}")
    print(f"✓ Collection contains {len(collection['questions'])} questions with {collection['run_metadata']['total_responses']} total responses")
    
    return output_path


def save_progressive_results(
    question: str,
    taxonomy_result: Dict[str, Any],
    taxonomy_metrics: Dict[str, Any],
    classification_results: List[Dict[str, Any]],
    classification_metrics: Dict[str, Any],
    original_json_path: str,
    output_dir: str,
    question_index: int,
    total_questions: int
) -> Dict[str, str]:
    """
    Save results progressively after each question is processed
    
    Args:
        question: The survey question that was processed
        taxonomy_result: Results from taxonomy generation
        taxonomy_metrics: Metrics from taxonomy generation
        classification_results: Results from response classification
        classification_metrics: Metrics from response classification
        original_json_path: Path to original JSON file
        output_dir: Base output directory
        question_index: Current question index (0-based)
        total_questions: Total number of questions being processed
        
    Returns:
        Dictionary with paths to saved files
    """
    import time
    from datetime import datetime
    
    # Create progress directory
    progress_dir = os.path.join(output_dir, "progress")
    if not os.path.exists(progress_dir):
        os.makedirs(progress_dir, exist_ok=True)
    
    # Generate safe filename from question
    safe_question = question.replace("?", "").replace("/", "_").replace("\\", "_")[:50]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    question_prefix = f"q{question_index+1:02d}_{safe_question}"
    
    saved_files = {}
    
    # 2. Save question summary
    try:
        summary_filename = f"{question_prefix}_summary_{timestamp}.json"
        summary_path = os.path.join(progress_dir, summary_filename)
        
        question_summary = {
            "question_info": {
                "question": question,
                "question_index": question_index,
                "total_questions": total_questions,
                "processed_at": datetime.now().isoformat()
            },
            "taxonomy_result": taxonomy_result,
            "taxonomy_metrics": taxonomy_metrics,
            "classification_metrics": {
                "total_responses": classification_metrics.get("total_responses", 0),
                "successful_classifications": classification_metrics.get("successful_classifications", 0),
                "human_review_needed": classification_metrics.get("human_review_needed", 0),
                "taxonomy_additions": classification_metrics.get("taxonomy_additions", 0),
                "errors": classification_metrics.get("errors", 0),
                "classification_cost_usd": classification_metrics.get("classification_cost_usd", 0.0),
                "validation_cost_usd": classification_metrics.get("validation_cost_usd", 0.0),
                "total_cost_usd": classification_metrics.get("total_cost_usd", 0.0),
                "processing_time_seconds": classification_metrics.get("processing_time_seconds", 0.0)
            },
            "final_taxonomy": classification_metrics.get("final_taxonomy", {}),
            "final_taxonomy_version": classification_metrics.get("final_taxonomy_version", "1.0")
        }
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(question_summary, f, ensure_ascii=False, indent=2)
        
        saved_files["summary"] = summary_path
        
    except Exception as e:
        print(f"⚠️  Warning: Could not save progressive summary for question {question_index+1}: {e}")
    
    # 3. Update progress manifest
    try:
        manifest_path = os.path.join(progress_dir, "progress_manifest.json")
        
        # Load existing manifest or create new
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
        else:
            manifest = {
                "started_at": datetime.now().isoformat(),
                "total_questions": total_questions,
                "completed_questions": [],
                "total_cost_usd": 0.0,
                "total_taxonomy_cost": 0.0,
                "total_classification_cost": 0.0,
                "total_validation_cost": 0.0
            }
        
        # Add this question to completed list
        question_entry = {
            "question_index": question_index,
            "question": question[:100] + "..." if len(question) > 100 else question,
            "completed_at": datetime.now().isoformat(),
            "taxonomy_cost": taxonomy_metrics.get("total_cost_usd", 0.0),
            "classification_cost": classification_metrics.get("classification_cost_usd", 0.0),
            "validation_cost": classification_metrics.get("validation_cost_usd", 0.0),
            "total_cost": taxonomy_metrics.get("total_cost_usd", 0.0) + classification_metrics.get("total_cost_usd", 0.0),
            "responses_processed": classification_metrics.get("total_responses", 0),
            "successful_classifications": classification_metrics.get("successful_classifications", 0),
            "files_saved": list(saved_files.keys())
        }
        
        manifest["completed_questions"].append(question_entry)
        manifest["total_cost_usd"] += question_entry["total_cost"]
        manifest["total_taxonomy_cost"] += question_entry["taxonomy_cost"]
        manifest["total_classification_cost"] += question_entry["classification_cost"] 
        manifest["total_validation_cost"] += question_entry["validation_cost"]
        manifest["last_updated"] = datetime.now().isoformat()
        
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        
        saved_files["manifest"] = manifest_path
        
    except Exception as e:
        print(f"⚠️  Warning: Could not update progress manifest: {e}")
    
    # Print progress update
    print(f"💾 Progressive save completed for question {question_index+1}/{total_questions}")
    if saved_files.get("summary"):
        print(f"   📊 Summary: {os.path.basename(saved_files['summary'])}")
    
    return saved_files