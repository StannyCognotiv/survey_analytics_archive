"""
Analysis Input Processor for University AI Readiness Proposal Generation System
Single responsibility: Transform raw survey data into LLM-optimized format for Step 1 analysis
Moved from data_formatter/data_formatter.py and adapted for analysis module integration
"""

import json
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
from collections import defaultdict, Counter
import numpy as np
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logging.getLogger('httpx').setLevel(logging.WARNING)  # Suppress HTTP request logs
logger = logging.getLogger(__name__)


@dataclass
class SurveyConfig:
    """Configuration for survey processing"""
    excluded_question_types: List[str] = None
    
    def __post_init__(self):
        if self.excluded_question_types is None:
            self.excluded_question_types = ['open_text']


class AnalysisInputProcessor:
    """Main processor for transforming survey data into LLM-optimized analysis input"""
    
    def __init__(self, config: SurveyConfig = None):
        self.config = config or SurveyConfig()
        self.validation_results = {}
        
    def format_inputs_for_analysis(self, survey_file_path: str, 
                                  quantitative_data_path: str, 
                                  qualitative_analysis_path: str) -> str:
        """
        Main processing pipeline to format inputs for analysis module
        
        Args:
            survey_file_path: Path to survey data JSON
            quantitative_data_path: Path to quantitative data JSON (same as survey_file_path for current format)
            qualitative_analysis_path: Path to qualitative analysis JSON
            
        Returns:
            Complete formatted survey data as single string for analysis prompt
        """
        logger.info("Starting survey data processing for analysis module")
        
        # Load data
        survey_data = self._load_json_file(survey_file_path)
        text_analysis = self._load_json_file(qualitative_analysis_path)
        
        # Phase 1: Input Processing & Validation
        logger.info("Phase 1: Input Processing & Validation")
        validated_data = self._validate_and_clean_data(survey_data)
        
        # Phase 2: Statistical Calculations
        logger.info("Phase 2: Statistical Calculations")
        statistics = self._calculate_statistics(validated_data, survey_data)
        
        # Phase 3: Text Analysis Integration
        logger.info("Phase 3: Text Analysis Integration")
        integrated_analysis = self._integrate_text_analysis(statistics, text_analysis)
        
        # Phase 4: Generate Complete Formatted Report
        logger.info("Phase 4: Generate Complete Formatted Report")
        complete_formatted_report = self._generate_markdown_report(integrated_analysis, survey_data, text_analysis)
        
        logger.info("Survey data processing for analysis completed")
        return complete_formatted_report
    
    def _load_json_file(self, file_path: str) -> Dict:
        """Load JSON file with error handling"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading {file_path}: {str(e)}")
            raise
    
    def _validate_and_clean_data(self, survey_data: Dict) -> pd.DataFrame:
        """Validate and clean survey data, return normalized DataFrame"""
        
        # Validate structure
        if 'responses' not in survey_data:
            raise ValueError("Missing 'responses' field in survey data")
        
        # Normalize responses to DataFrame
        normalized_responses = []
        
        for response in survey_data['responses']:
            respondent_id = response['respondent_profile']['profile_id']
            stakeholder_group = response['respondent_profile']['stakeholder_group']
            
            for question in response['survey_responses']:
                # Validate question structure
                required_fields = ['question_id', 'question_topic', 'question_sub_topic', 
                                 'question_type', 'user_choice']
                if not all(field in question for field in required_fields):
                    logger.warning(f"Question missing required fields: {question.get('question_id', 'unknown')}")
                    continue
                
                # Validate scale range for Likert questions
                if question['question_type'] == 'likert_scale':
                    if 'scale_range' not in question:
                        logger.warning(f"Likert question missing scale_range: {question['question_id']}")
                        continue
                    
                    # Parse scale range (e.g., "1-5")
                    try:
                        scale_parts = question['scale_range'].split('-')
                        min_scale = int(scale_parts[0])
                        max_scale = int(scale_parts[1])
                        
                        # Validate response within range
                        if isinstance(question['user_choice'], (int, float)):
                            if not (min_scale <= question['user_choice'] <= max_scale):
                                logger.warning(f"Response out of range for {question['question_id']}: {question['user_choice']}")
                                continue
                        else:
                            logger.warning(f"Invalid response type for Likert question {question['question_id']}: {question['user_choice']}")
                            continue
                            
                    except (ValueError, IndexError):
                        logger.warning(f"Invalid scale_range format: {question.get('scale_range')}")
                        continue
                
                # Add to normalized responses
                normalized_responses.append({
                    'respondent_id': respondent_id,
                    'stakeholder_group': stakeholder_group,
                    'question_id': question['question_id'],
                    'question_topic': question['question_topic'],
                    'question_sub_topic': question['question_sub_topic'],
                    'question_type': question['question_type'],
                    'question_text': question.get('question_text', ''),
                    'user_choice': question['user_choice'],
                    'scale_range': question.get('scale_range'),
                    'options': question.get('options', [])
                })
        
        df = pd.DataFrame(normalized_responses)
        logger.info(f"Validated {len(df)} responses from {df['respondent_id'].nunique()} respondents")
        
        return df
    
    def _calculate_statistics(self, df: pd.DataFrame, survey_data: Dict) -> Dict:
        """Calculate comprehensive statistics"""
        
        stats = {
            'overall_stats': self._calculate_overall_stats(df, survey_data),
            'topic_overview': self._calculate_topic_overview(df),
            'stakeholder_breakdown': self._calculate_stakeholder_breakdown(df),
            'detailed_stats': self._calculate_detailed_stats(df)
        }
        
        return stats
    
    def _calculate_overall_stats(self, df: pd.DataFrame, survey_data: Dict) -> Dict:
        """Calculate overall survey statistics"""
        
        total_questions = df['question_id'].nunique()
        total_respondents_actual = df['respondent_id'].nunique()
        total_respondents_metadata = survey_data.get('batch_metadata', {}).get('total_responses', total_respondents_actual)
        
        # Stakeholder distribution
        stakeholder_dist = df['stakeholder_group'].value_counts().to_dict()
        capitalized_stakeholder_dist = {
            stakeholder.capitalize(): count 
            for stakeholder, count in stakeholder_dist.items()
        }
        
        return {
            'total_questions': total_questions,
            'total_respondents_actual': total_respondents_actual,
            'total_respondents_metadata': total_respondents_metadata,
            'stakeholder_distribution': capitalized_stakeholder_dist,
            'batch_metadata': survey_data.get('batch_metadata', {})
        }
    
    def _calculate_topic_overview(self, df: pd.DataFrame) -> Dict:
        """Calculate topic-level mean scores (for backward compatibility)"""
        
        # Filter only Likert scale questions for mean calculation
        likert_df = df[df['question_type'] == 'likert_scale'].copy()
        
        if likert_df.empty:
            return {}
        
        # Group by topic and stakeholder, calculate means
        topic_means = (likert_df.groupby(['question_topic', 'stakeholder_group'])['user_choice']
                      .mean()
                      .round(2)
                      .to_dict())
        
        return topic_means
    
    def _calculate_stakeholder_breakdown(self, df: pd.DataFrame) -> Dict:
        """Calculate stakeholder-centric breakdown for Numerical Scale Responses section"""
        
        # Filter only Likert scale questions
        likert_df = df[df['question_type'] == 'likert_scale'].copy()
        
        if likert_df.empty:
            return {}
        
        stakeholder_breakdown = {}
        
        for stakeholder in df['stakeholder_group'].unique():
            stakeholder_data = likert_df[likert_df['stakeholder_group'] == stakeholder]
            
            # Calculate sample size
            sample_size = stakeholder_data['respondent_id'].nunique()
            
            # Calculate mean scores by topic
            topic_means = (stakeholder_data.groupby('question_topic')['user_choice']
                          .mean()
                          .round(2)
                          .to_dict())
            
            # Capitalize stakeholder name
            capitalized_stakeholder = stakeholder.capitalize()
            
            stakeholder_breakdown[capitalized_stakeholder] = {
                'sample_size': sample_size,
                'topic_means': topic_means
            }
        
        return stakeholder_breakdown
    
    def _calculate_detailed_stats(self, df: pd.DataFrame) -> Dict:
        """Calculate detailed statistics by topic, stakeholder, and subtopic"""
        
        detailed_stats = defaultdict(lambda: defaultdict(dict))
        
        # Get unique combinations
        topics = df['question_topic'].unique()
        stakeholder_groups = df['stakeholder_group'].unique()
        
        for topic in topics:
            for stakeholder in stakeholder_groups:
                # Filter data for this combination
                topic_stakeholder_df = df[
                    (df['question_topic'] == topic) & 
                    (df['stakeholder_group'] == stakeholder)
                ]
                
                if topic_stakeholder_df.empty:
                    continue
                
                # Calculate subtopic statistics
                subtopic_stats = self._calculate_subtopic_stats(topic_stakeholder_df)
                
                # Calculate MCQ statistics
                mcq_stats = self._calculate_mcq_stats(topic_stakeholder_df)
                
                # Calculate Likert statistics
                likert_stats = self._calculate_likert_stats(topic_stakeholder_df)
                
                # Capitalize stakeholder name
                capitalized_stakeholder = stakeholder.capitalize()
                
                detailed_stats[topic][capitalized_stakeholder] = {
                    'subtopic_stats': subtopic_stats,
                    'mcq_stats': mcq_stats,
                    'likert_stats': likert_stats
                }
        
        return dict(detailed_stats)
    
    def _calculate_subtopic_stats(self, df: pd.DataFrame) -> Dict:
        """Calculate mean scores by subtopic (Likert only)"""
        
        likert_df = df[df['question_type'] == 'likert_scale']
        
        if likert_df.empty:
            return {}
        
        subtopic_means = (likert_df.groupby('question_sub_topic')['user_choice']
                         .mean()
                         .round(2)
                         .to_dict())
        
        return subtopic_means
    
    def _calculate_mcq_stats(self, df: pd.DataFrame) -> Dict:
        """Calculate MCQ response distributions"""
        
        mcq_df = df[df['question_type'] == 'multiple_choice']
        
        if mcq_df.empty:
            return {}
        
        mcq_stats = {}
        
        for question_id in mcq_df['question_id'].unique():
            question_df = mcq_df[mcq_df['question_id'] == question_id]
            
            # Get question details
            question_text = question_df['question_text'].iloc[0]
            subtopic = question_df['question_sub_topic'].iloc[0]
            
            # Calculate distribution
            response_counts = question_df['user_choice'].value_counts()
            total_responses = len(question_df)
            
            distribution = {}
            for choice, count in response_counts.items():
                percentage = (count / total_responses) * 100
                distribution[choice] = {'count': count, 'percentage': percentage}
            
            mcq_stats[question_id] = {
                'question_text': question_text,
                'subtopic': subtopic,
                'total_responses': total_responses,
                'distribution': distribution
            }
        
        return mcq_stats
    
    def _calculate_likert_stats(self, df: pd.DataFrame) -> Dict:
        """Calculate Likert scale response statistics"""
        
        likert_df = df[df['question_type'] == 'likert_scale']
        
        if likert_df.empty:
            return {}
        
        likert_stats = {}
        
        for question_id in likert_df['question_id'].unique():
            question_df = likert_df[likert_df['question_id'] == question_id]
            
            # Get question details
            question_text = question_df['question_text'].iloc[0]
            subtopic = question_df['question_sub_topic'].iloc[0]
            scale_range = question_df['scale_range'].iloc[0]
            
            # Parse scale range
            min_scale, max_scale = map(int, scale_range.split('-'))
            
            # Calculate statistics
            responses = question_df['user_choice'].tolist()
            mean_score = np.mean(responses)
            total_responses = len(responses)
            
            # Calculate distribution
            distribution = {}
            for scale_value in range(min_scale, max_scale + 1):
                count = responses.count(scale_value)
                percentage = (count / total_responses) * 100 if total_responses > 0 else 0
                distribution[scale_value] = {'count': count, 'percentage': percentage}
            
            likert_stats[question_id] = {
                'question_text': question_text,
                'subtopic': subtopic,
                'mean_score': round(mean_score, 2),
                'max_scale': max_scale,
                'total_responses': total_responses,
                'distribution': distribution
            }
        
        return likert_stats
    
    def _integrate_text_analysis(self, statistics: Dict, text_analysis: Dict) -> Dict:
        """Integrate text analysis with quantitative statistics"""
        
        # Add text analysis to the statistics structure
        text_data = {}
        
        for question_data in text_analysis.get('survey_questions', []):
            question_id = question_data['question_id']
            topic = question_data['question_topic']
            
            if topic not in text_data:
                text_data[topic] = {}
            
            text_data[topic][question_id] = {
                'question_text': question_data['question_text'],
                'total_responses': question_data['total_responses'],
                'stakeholder_analysis': question_data['stakeholder_analysis']
            }
        
        statistics['text_analysis'] = text_data
        return statistics
    
    def _generate_survey_questions_section(self, integrated_data: Dict, survey_data: Dict) -> str:
        """Generate Survey Questions section of markdown"""
        
        markdown = ["# Complete Survey Questions", "", "## Survey Questions by Topic"]
        
        # Get all questions organized by topic and subtopic
        questions_by_topic = defaultdict(lambda: defaultdict(list))
        
        # Extract questions from survey data
        for response in survey_data.get('responses', []):
            for question in response['survey_responses']:
                topic = question['question_topic']
                subtopic = question['question_sub_topic']
                
                # Create question entry if not exists
                question_key = question['question_id']
                if not any(q['question_id'] == question_key for q in questions_by_topic[topic][subtopic]):
                    question_entry = {
                        'question_id': question['question_id'],
                        'question_text': question.get('question_text', ''),
                        'question_type': question['question_type'],
                        'scale_range': question.get('scale_range'),
                        'options': question.get('options', [])
                    }
                    questions_by_topic[topic][subtopic].append(question_entry)
        
        # Generate markdown for each topic
        for i, topic in enumerate(sorted(questions_by_topic.keys()), 1):
            # Format topic name for display
            topic_display = topic.replace('_', ' ').title()
            markdown.extend(["", f"### TOPIC {i}: {topic_display}"])
            
            for subtopic in sorted(questions_by_topic[topic].keys()):
                # Format subtopic name for display
                subtopic_display = subtopic.replace('_', ' ').title()
                markdown.extend(["", f"#### {subtopic_display}"])
                
                # Add questions
                for j, question in enumerate(questions_by_topic[topic][subtopic], 1):
                    question_type_display = self._format_question_type_for_display(question)
                    markdown.append(f"{j}. ({question_type_display}) {question['question_text']}")
        
        return '\n'.join(markdown)
    
    def _format_question_type_for_display(self, question: Dict) -> str:
        """Format question type for display in survey questions section"""
        
        question_type = question['question_type']
        
        if question_type == 'likert_scale':
            scale_range = question.get('scale_range', '1-5')
            return f"Scale {scale_range}"
        elif question_type == 'multiple_choice':
            return "Multiple Choice"
        elif question_type == 'open_text':
            return "Open"
        else:
            return question_type.replace('_', ' ').title()
    
    def _generate_numerical_scale_responses_section(self, integrated_data: Dict) -> str:
        """Generate Numerical Scale Responses section"""
        
        stakeholder_breakdown = integrated_data['stakeholder_breakdown']
        
        markdown = ["# Numerical Scale Responses", "", "## Stakeholder Breakdown Analysis"]
        
        for stakeholder, data in sorted(stakeholder_breakdown.items()):
            sample_size = data['sample_size']
            topic_means = data['topic_means']
            
            markdown.extend(["", f"### {stakeholder} Stakeholder Group (n={sample_size})"])
            
            for topic, mean_score in sorted(topic_means.items()):
                markdown.append(f"- {topic}: {mean_score:.3f}/5.0")
        
        return '\n'.join(markdown)
    
    def _generate_complete_topic_analysis(self, integrated_data: Dict) -> str:
        """Generate complete topic analysis including open-ended responses"""
        
        markdown = ["# Open-ended Responses"]
        
        # Get topics from data
        topics = self._get_topics_from_data(integrated_data)
        
        for i, topic in enumerate(topics, 1):
            topic_display = topic.replace('_', ' ').title()
            markdown.extend(["", f"## Topic {i}: {topic_display}"])
            
            # Get stakeholder groups for this topic
            stakeholder_groups = set()
            if topic in integrated_data.get('detailed_stats', {}):
                stakeholder_groups.update(integrated_data['detailed_stats'][topic].keys())
            
            # Generate section for each stakeholder group
            for stakeholder in sorted(stakeholder_groups):
                markdown.extend(["", f"### {stakeholder} Stakeholder Group"])
                
                # Open-Ended Question Analysis
                if topic in integrated_data.get('text_analysis', {}):
                    markdown.extend(self._generate_text_analysis_markdown(
                        integrated_data['text_analysis'][topic], stakeholder))
        
        return '\n'.join(markdown)
    
    def _get_topics_from_data(self, integrated_data: Dict) -> List[str]:
        """Get ordered list of topics from data"""
        
        topics = set()
        
        # Get topics from detailed stats
        if 'detailed_stats' in integrated_data:
            topics.update(integrated_data['detailed_stats'].keys())
        
        # Get topics from text analysis
        if 'text_analysis' in integrated_data:
            topics.update(integrated_data['text_analysis'].keys())
        
        return sorted(list(topics))
    
    def _generate_text_analysis_markdown(self, text_analysis: Dict, target_stakeholder: str) -> List[str]:
        """Generate markdown for text analysis (open-ended questions)"""
        
        markdown = []
        
        for question_id, data in text_analysis.items():
            # Calculate total classification tags for this stakeholder
            target_stakeholder_lower = target_stakeholder.lower()
            total_tags = 0

            if target_stakeholder_lower in data['stakeholder_analysis']:
                stakeholder_analysis = data['stakeholder_analysis'][target_stakeholder_lower]
                total_tags = sum(stakeholder_analysis.get('tier1_summary', {}).values())

            markdown.extend([
                "",
                f"**Question: {data['question_text']}**",
                f"- **Total Responses**: {total_tags}"
            ])

            # Find stakeholder analysis that matches our target stakeholder (lowercase)
            target_stakeholder_lower = target_stakeholder.lower()
            
            # Combine analysis from the target stakeholder
            combined_tier1 = defaultdict(int)
            combined_tier2 = defaultdict(lambda: defaultdict(int))
            
            if target_stakeholder_lower in data['stakeholder_analysis']:
                stakeholder_analysis = data['stakeholder_analysis'][target_stakeholder_lower]
                
                # Get tier1 summary
                for category, count in stakeholder_analysis.get('tier1_summary', {}).items():
                    combined_tier1[category] = count
                
                # Get tier2 detailed
                for detail in stakeholder_analysis.get('tier2_detailed', []):
                    tier1_group = detail['tier1_group']
                    category_name = detail['category_name']
                    count = detail['count']
                    combined_tier2[tier1_group][category_name] = count
            
            # Calculate total classification tags for percentage calculation
            total_tags = sum(combined_tier1.values())
            
            # Generate markdown from combined data
            if combined_tier1 and total_tags > 0:
                markdown.append("")
                
                for tier1_category in sorted(combined_tier1.keys()):
                    count = combined_tier1[tier1_category]
                    percentage = (count / total_tags) * 100
                    
                    markdown.append(f"- {tier1_category}: {count} responses ({percentage:.1f}%)")
                    
                    # Add tier2 details
                    if tier1_category in combined_tier2:
                        for category_name in sorted(combined_tier2[tier1_category].keys()):
                            detail_count = combined_tier2[tier1_category][category_name]
                            detail_percentage = (detail_count / total_tags) * 100
                            markdown.append(f"  - {category_name}: {detail_count} response{'s' if detail_count != 1 else ''} ({detail_percentage:.1f}%)")
        
        return markdown
    
    def _generate_markdown_report(self, integrated_data: Dict, survey_data: Dict, text_analysis: Dict) -> str:
        """Generate comprehensive markdown report"""
        
        markdown_parts = []
        
        # Generate Survey Questions section
        markdown_parts.append(self._generate_survey_questions_section(integrated_data, survey_data))
        
        # Generate Data section
        markdown_parts.append(self._generate_data_section(integrated_data))
        
        # Generate Numerical Scale Responses section
        markdown_parts.append(self._generate_numerical_scale_responses_section(integrated_data))
        
        # Generate Topic sections
        topics = self._get_topics_from_data(integrated_data)
        for i, topic in enumerate(topics, 1):
            markdown_parts.append(self._generate_topic_section(topic, i, integrated_data))
        
        return '\n\n'.join(markdown_parts)
    
    def _generate_data_section(self, integrated_data: Dict) -> str:
        """Generate Data section of markdown (Overall Statistics only)"""
        
        overall_stats = integrated_data['overall_stats']
        
        markdown = ["# Data", "", "## Overall Statistics"]
        
        # Overall statistics
        total_questions = overall_stats['total_questions']
        total_respondents = overall_stats['total_respondents_metadata']
        respondents_sample = overall_stats['total_respondents_actual']
        
        markdown.extend([
            f"- **Total Survey Questions**: {total_questions} questions",
            f"- **Total Respondents**: {respondents_sample} respondents (sample data)" if respondents_sample != total_respondents else f"- **Total Respondents**: {total_respondents} respondents",
            "- **Respondents by Stakeholder Group**:"
        ])
        
        # Stakeholder distribution
        stakeholder_dist = overall_stats['stakeholder_distribution']
        
        for stakeholder, count in stakeholder_dist.items():
            markdown.append(f"  - {stakeholder}: {count} respondent{'s' if count != 1 else ''}")
        
        return '\n'.join(markdown)
    
    def _generate_topic_section(self, topic: str, topic_number: int, integrated_data: Dict) -> str:
        """Generate individual topic section"""
        
        topic_display = topic.replace('_', ' ').title()
        markdown = [f"# Topic {topic_number}: {topic_display}"]
        
        # Get stakeholder groups for this topic
        stakeholder_groups = set()
        
        if topic in integrated_data.get('detailed_stats', {}):
            stakeholder_groups.update(integrated_data['detailed_stats'][topic].keys())
        
        # Generate section for each stakeholder group
        for stakeholder in sorted(stakeholder_groups):
            markdown.extend(["", f"## {stakeholder} Stakeholder Group"])
            
            # Get data for this topic-stakeholder combination
            topic_data = integrated_data['detailed_stats'][topic][stakeholder]
            
            # Subsection Statistics
            if topic_data['subtopic_stats']:
                markdown.extend(["", "### Subsection Statistics"])
                for subtopic, mean_score in sorted(topic_data['subtopic_stats'].items()):
                    subtopic_display = subtopic.replace('_', ' ').title()
                    markdown.append(f"- **{subtopic_display}**: Mean = {mean_score:.3f}")
            
            # MCQ Question Statistics
            if topic_data['mcq_stats']:
                markdown.extend(["", "### MCQ Question Statistics"])
                markdown.extend(self._generate_mcq_stats_markdown(topic_data['mcq_stats']))
            
            # Likert Scale Question Statistics
            if topic_data['likert_stats']:
                markdown.extend(["", "### Likert Scale Question Statistics"])
                markdown.extend(self._generate_likert_stats_markdown(topic_data['likert_stats']))
            
            # Open-Ended Question Analysis
            if topic in integrated_data.get('text_analysis', {}):
                markdown.extend(["", "### Open-Ended Question Analysis"])
                markdown.extend(self._generate_text_analysis_markdown(
                    integrated_data['text_analysis'][topic], stakeholder))
        
        return '\n'.join(markdown)
    
    def _generate_mcq_stats_markdown(self, mcq_stats: Dict) -> List[str]:
        """Generate markdown for MCQ statistics"""
        
        markdown = []
        
        # Group by subtopic
        subtopic_questions = defaultdict(list)
        for question_id, data in mcq_stats.items():
            subtopic_questions[data['subtopic']].append((question_id, data))
        
        for subtopic in sorted(subtopic_questions.keys()):
            subtopic_display = subtopic.replace('_', ' ').title()
            markdown.extend(["", f"#### {subtopic_display}"])
            
            for question_id, data in subtopic_questions[subtopic]:
                markdown.extend([
                    "",
                    f"Question: {data['question_text']}",
                    f"- Responses (n={data['total_responses']})"
                ])
                
                # Distribution
                distribution_parts = []
                for choice, stats in data['distribution'].items():
                    distribution_parts.append(f"{choice}:{stats['count']}({stats['percentage']:.1f}%)")
                
                markdown.append(f"- Distribution: {' | '.join(distribution_parts)}")
        
        return markdown
    
    def _generate_likert_stats_markdown(self, likert_stats: Dict) -> List[str]:
        """Generate markdown for Likert scale statistics"""
        
        markdown = []
        
        # Group by subtopic
        subtopic_questions = defaultdict(list)
        for question_id, data in likert_stats.items():
            subtopic_questions[data['subtopic']].append((question_id, data))
        
        for subtopic in sorted(subtopic_questions.keys()):
            subtopic_display = subtopic.replace('_', ' ').title()
            markdown.extend(["", f"#### {subtopic_display}"])
            
            for question_id, data in subtopic_questions[subtopic]:
                markdown.extend([
                    "",
                    f"Question: {data['question_text']}",
                    f"- Score: {data['mean_score']}/{data['max_scale']}.0 (n={data['total_responses']})"
                ])
                
                # Distribution
                distribution_parts = []
                for scale_value in sorted(data['distribution'].keys()):
                    stats = data['distribution'][scale_value]
                    distribution_parts.append(f"{scale_value}:{stats['count']}({stats['percentage']:.1f}%)")
                
                markdown.append(f"- Distribution: {' | '.join(distribution_parts)}")
        
        return markdown