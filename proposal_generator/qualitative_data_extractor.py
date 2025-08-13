#!/usr/bin/env python3
"""
Survey Qualitative Data Extractor
Extracts open-ended responses and formats them for text analysis processing
"""

import json
import sys
from typing import Dict, List, Any, Optional
from collections import defaultdict, Counter
from dataclasses import dataclass
import os

@dataclass
class QualitativeConfig:
    """Configuration for qualitative data extraction"""
    pass  # No hardcoded mappings needed

class QualitativeExtractor:
    """
    Extracts and structures qualitative survey responses for text analysis
    """
    
    def __init__(self, config: QualitativeConfig = None):
        self.config = config or QualitativeConfig()
        self.raw_data = None
        self.extracted_data = None
        self.warnings = []
    
    def load_data(self, json_file_path: str) -> bool:
        """Load raw survey data from JSON file"""
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                self.raw_data = json.load(f)
            
            print(f"✅ Successfully loaded survey data")
            print(f"   - Total responses: {len(self.raw_data.get('responses', []))}")
            print(f"   - Batch metadata: {bool(self.raw_data.get('batch_metadata'))}")
            
            return True
            
        except FileNotFoundError:
            print(f"❌ Error: File '{json_file_path}' not found")
            return False
        except json.JSONDecodeError as e:
            print(f"❌ Error: Invalid JSON format - {e}")
            return False
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def extract_question_metadata(self, question_data: Dict[str, Any]) -> Dict[str, str]:
        """Extract topic and subtopic directly from question data"""
        return {
            'question_topic': question_data.get('question_topic', 'unknown'),
            'question_sub_topic': question_data.get('question_sub_topic', 'unknown')
        }
    
    def clean_response_text(self, response_text: Any) -> Optional[str]:
        """Clean and validate response text"""
        if response_text is None:
            return None
            
        # Convert to string and strip whitespace
        text = str(response_text).strip()
        
        # Return None for empty responses
        if not text or text.lower() in ['', 'none', 'null', 'n/a']:
            return None
            
        return text
    
    def extract_metadata(self) -> Dict[str, Any]:
        """Extract survey metadata for the output file"""
        batch_metadata = self.raw_data.get('batch_metadata', {})
        
        # Count stakeholder distribution for qualitative responses
        stakeholder_counts = defaultdict(int)
        total_qualitative_responses = 0
        questions_by_topic = defaultdict(int)
        
        # Collect all open-ended questions first
        open_questions = set()
        
        for response in self.raw_data.get('responses', []):
            stakeholder_group = response.get('respondent_profile', {}).get('stakeholder_group', 'unknown')
            
            for question in response.get('survey_responses', []):
                question_type = question.get('question_type', '')
                question_id = question.get('question_id', '')
                
                if question_type == 'open_text':
                    open_questions.add(question_id)
                    
                    # Count qualitative responses by stakeholder
                    user_choice = self.clean_response_text(question.get('user_choice'))
                    if user_choice:
                        stakeholder_counts[stakeholder_group] += 1
                        total_qualitative_responses += 1
                        
                        # Count questions by topic (pillar)
                        topic = question.get('question_topic', 'unknown')
                        questions_by_topic[topic] += 0  # Initialize if not exists
        
        # Count unique questions by topic (pillar)
        question_topics = {}
        for response in self.raw_data.get('responses', []):
            for question in response.get('survey_responses', []):
                if question.get('question_type') == 'open_text':
                    question_id = question.get('question_id', '')
                    topic = question.get('question_topic', 'unknown')
                    question_topics[question_id] = topic
        
        for question_id, topic in question_topics.items():
            questions_by_topic[topic] += 1

        for group in stakeholder_counts:
            if len(open_questions) > 0:
                stakeholder_counts[group] = stakeholder_counts[group] // len(open_questions)
            else:
                stakeholder_counts[group] = 0  # No open questions to distribute across
        
        return {
            'survey_id': batch_metadata.get('survey_id', 'unknown'),
            'university_id': batch_metadata.get('university_id', 'unknown'),
            'total_open_questions': len(open_questions),
            'total_qualitative_responses': total_qualitative_responses,
            'collection_period': batch_metadata.get('collection_period', {}),
            'stakeholder_distribution': dict(stakeholder_counts),
            'questions_by_topic': dict(questions_by_topic)
        }
    
    def extract_qualitative_responses(self) -> Dict[str, Any]:
        """Extract and structure all qualitative responses"""
        
        if not self.raw_data:
            print("❌ Error: No data loaded. Call load_data() first.")
            return {}
        
        print("🔄 Extracting qualitative responses...")
        
        # Check if survey has any open-text questions
        has_open_text = any(
            question.get('question_type') == 'open_text'
            for response in self.raw_data.get('responses', [])
            for question in response.get('survey_responses', [])
        )

        if not has_open_text:
            print("ℹ️  No open-text questions found in survey data")
            print("   Returning empty qualitative dataset")
            return {}
        
        # Collect all open-ended questions and their responses
        questions_data = defaultdict(lambda: {
            'question_text': '',
            'question_topic': '',
            'question_sub_topic': '',
            'responses': defaultdict(list)
        })
        
        processed_responses = 0
        empty_responses = 0
        
        # Process each survey response
        for response in self.raw_data.get('responses', []):
            profile_id = response.get('respondent_profile', {}).get('profile_id', 'unknown')
            stakeholder_group = response.get('respondent_profile', {}).get('stakeholder_group', 'unknown')
            
            for question in response.get('survey_responses', []):
                question_type = question.get('question_type', '')
                question_id = question.get('question_id', '')
                
                # Only process open-ended questions
                if question_type == 'open_text':
                    question_text = question.get('question_text', '')
                    user_choice = self.clean_response_text(question.get('user_choice'))
                    
                    # Extract question metadata directly from question data
                    metadata = self.extract_question_metadata(question)
                    
                    # Store question metadata (first time we see this question)
                    if not questions_data[question_id]['question_text']:
                        questions_data[question_id]['question_text'] = question_text
                        questions_data[question_id]['question_topic'] = metadata['question_topic']
                        questions_data[question_id]['question_sub_topic'] = metadata['question_sub_topic']
                    
                    # Store response if not empty
                    if user_choice:
                        questions_data[question_id]['responses'][stakeholder_group].append({
                            'profile_id': profile_id,
                            'user_choice': user_choice
                        })
                        processed_responses += 1
                    else:
                        empty_responses += 1
        
        print(f"✅ Extraction complete:")
        print(f"   - Open-ended questions found: {len(questions_data)}")
        print(f"   - Valid responses extracted: {processed_responses}")
        print(f"   - Empty responses skipped: {empty_responses}")
        
        if self.warnings:
            print(f"⚠️  Warnings generated: {len(self.warnings)}")
        
        return dict(questions_data)
    
    def structure_output_data(self, questions_data: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Structure the final output data"""
        
        structured_questions = []
        
        for question_id, question_info in questions_data.items():
            # Convert defaultdict to regular dict for JSON serialization
            responses_by_stakeholder = {}
            
            for stakeholder_group, responses in question_info['responses'].items():
                if responses:  # Only include stakeholder groups with responses
                    responses_by_stakeholder[stakeholder_group] = responses
            
            structured_question = {
                'question_id': question_id,
                'question_topic': question_info['question_topic'],
                'question_sub_topic': question_info['question_sub_topic'],
                'question_text': question_info['question_text'],
                'responses': responses_by_stakeholder
            }
            
            structured_questions.append(structured_question)
        
        # Sort questions by ID for consistent output
        structured_questions.sort(key=lambda x: x['question_id'])
        
        return {
            'metadata': metadata,
            'questions': structured_questions
        }
    
    def generate_summary_report(self, output_data: Dict[str, Any]) -> str:
        """Generate a summary report of the extraction"""
        
        metadata = output_data['metadata']
        questions = output_data['questions']
        
        # Calculate summary statistics
        total_questions = len(questions)
        total_responses = sum(
            len(responses) 
            for question in questions 
            for responses in question['responses'].values()
        )
        
        # Count responses by stakeholder
        stakeholder_response_counts = defaultdict(int)
        for question in questions:
            for stakeholder, responses in question['responses'].items():
                stakeholder_response_counts[stakeholder] += len(responses)
        
        # Count questions by pillar
        pillar_question_counts = defaultdict(int)
        for question in questions:
            pillar = question['question_topic']
            pillar_question_counts[pillar] += 1
        
        # Calculate average responses per question (fix format specifier issue)
        avg_responses_per_question = f"{total_responses / total_questions:.1f}" if total_questions > 0 else "N/A"
        
        report = f"""
📊 QUALITATIVE DATA EXTRACTION SUMMARY REPORT
{'=' * 60}

SURVEY METADATA:
- Survey ID: {metadata['survey_id']}
- University ID: {metadata['university_id']}
- Collection Period: {metadata['collection_period'].get('start_date', 'N/A')} to {metadata['collection_period'].get('end_date', 'N/A')}

EXTRACTION RESULTS:
- Total Open-Ended Questions: {total_questions}
- Total Qualitative Responses: {total_responses}
- Average Responses per Question: {avg_responses_per_question}

RESPONSES BY STAKEHOLDER GROUP:
"""
        
        for stakeholder, count in sorted(stakeholder_response_counts.items()):
            percentage = (count / total_responses) * 100 if total_responses > 0 else 0
            report += f"- {stakeholder}: {count} responses ({percentage:.1f}%)\n"
        
        report += f"\nQUESTIONS BY TOPIC:\n"
        for topic, count in sorted(pillar_question_counts.items()):
            report += f"- {topic}: {count} questions\n"
        
        if self.warnings:
            report += f"\nWARNINGS ({len(self.warnings)}):\n"
            for warning in self.warnings[:10]:  # Show first 10 warnings
                report += f"- {warning}\n"
            if len(self.warnings) > 10:
                report += f"- ... and {len(self.warnings) - 10} more warnings\n"
        
        report += f"\n{'=' * 60}\n"
        
        return report
    
    def export_to_json(self, output_data: Dict[str, Any], output_file_path: str) -> bool:
        """Export structured data to JSON file"""
        try:
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Qualitative data exported to: {output_file_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error exporting to JSON: {e}")
            return False
    
    def process_survey(self, input_file_path: str, output_file_path: str = None) -> Dict[str, Any]:
        """Complete processing pipeline"""
        
        print("🚀 Starting Qualitative Data Extraction")
        print("=" * 60)
        
        # Set default output path if not provided
        if not output_file_path:
            base_name = os.path.splitext(os.path.basename(input_file_path))[0]
            output_file_path = f"{base_name}_qualitative_extracted.json"
        
        # Step 1: Load data
        if not self.load_data(input_file_path):
            return {}
        
        # Step 2: Extract metadata
        print("\n🔄 Extracting survey metadata...")
        metadata = self.extract_metadata()
        
        # Step 3: Extract qualitative responses
        print("\n🔄 Processing qualitative responses...")
        questions_data = self.extract_qualitative_responses()
        
        # Step 4: Structure output data
        print("\n🔄 Structuring output data...")
        output_data = self.structure_output_data(questions_data, metadata)
        
        # Step 5: Generate summary report
        summary_report = self.generate_summary_report(output_data)
        print(summary_report)
        
        # Step 6: Export to JSON
        if self.export_to_json(output_data, output_file_path):
            print(f"📁 Output file: {output_file_path}")
            
            # Also save summary report
            report_file_path = output_file_path.replace('.json', '_summary_report.txt')
            with open(report_file_path, 'w', encoding='utf-8') as f:
                f.write(summary_report)
            print(f"📁 Summary report: {report_file_path}")
        
        self.extracted_data = output_data
        return output_data


def extract_qualitative_data(input_file_path: str, output_file_path: str = None) -> Dict[str, Any]:
    """
    Extract qualitative data from survey JSON file
    
    Args:
        input_file_path (str): Path to the input JSON survey data file
        output_file_path (str, optional): Path for output JSON file. If None, auto-generates filename.
    
    Returns:
        Dict[str, Any]: Standardized API response with success status, output file path, and metadata
        {
            "success": bool,
            "output_file": str,
            "metadata": {
                "total_responses": int,
                "questions_processed": int,
                "stakeholder_groups": list,
                "duration_seconds": float
            },
            "error_message": str  # Only present if success=False
        }
        
    Example:
        # Basic usage
        result = extract_qualitative_data("survey_data.json")
        
        # With custom output path
        result = extract_qualitative_data("survey_data.json", "extracted_responses.json")
    """
    import time
    start_time = time.time()
    
    try:
        # Initialize extractor
        extractor = QualitativeExtractor()
        
        # Process survey data
        extraction_result = extractor.process_survey(input_file_path, output_file_path)
        
        if extraction_result:
            duration = time.time() - start_time
            metadata = extraction_result.get('metadata', {})
            
            # Determine the actual output file path
            if not output_file_path:
                import os
                base_name = os.path.splitext(os.path.basename(input_file_path))[0]
                output_file_path = f"{base_name}_qualitative_extracted.json"
            
            print("\n🎉 Qualitative data extraction completed successfully!")
            print(f"📄 Ready for text analysis processing")
            
            return {
                "success": True,
                "output_file": output_file_path,
                "metadata": {
                    "total_responses": metadata.get('total_qualitative_responses', 0),
                    "questions_processed": len(extraction_result.get('questions', [])),
                    "stakeholder_groups": list(metadata.get('stakeholder_distribution', {}).keys()),
                    "duration_seconds": round(duration, 2)
                }
            }
        else:
            print("\n❌ Extraction failed. Please check the error messages above.")
            return {
                "success": False,
                "error_message": "Qualitative data extraction failed - no output data generated"
            }
            
    except Exception as e:
        duration = time.time() - start_time
        error_msg = f"Qualitative data extraction error: {str(e)}"
        print(f"\n❌ {error_msg}")
        
        return {
            "success": False,
            "error_message": error_msg,
            "metadata": {
                "duration_seconds": round(duration, 2)
            }
        }

if __name__ == "__main__":
    input_file_path = "202507 - Proposal Integrator/vietnam_responses_survey_data.json"
    output_file_path = "202507 - Proposal Integrator/vietnam_qualitative_responses_data.json"
    extract_qualitative_data(input_file_path, output_file_path)