import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import re


class AnalysisReportGenerator:
    """
    Analysis Report Generator for Survey Classification Results
    
    This class provides functionality to generate comprehensive analysis reports
    from unified survey classification data, including CSV exports and professional
    pie charts.
    """
    
    @staticmethod
    def clean_filename(text, max_length=100):
        """Clean text for use as filename by removing illegal characters"""
        # Remove special characters and replace with underscore or remove
        cleaned = re.sub(r'[<>:"/\\|?*\[\]{}().,;!@#$%^&+=]', '', text)
        # Replace multiple spaces with single underscore
        cleaned = re.sub(r'\s+', '_', cleaned.strip())
        # Remove leading/trailing underscores
        cleaned = cleaned.strip('_')
        # Limit length
        if len(cleaned) > max_length:
            cleaned = cleaned[:max_length].rstrip('_')
        return cleaned

    @staticmethod
    def load_unified_data(filepath):
        """Load unified survey data from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as file:
            return json.load(file)

    @staticmethod
    def create_tier1_dataframe(survey_data):
        """Create Tier 1 analysis DataFrame"""
        rows = []
        
        for question in survey_data['survey_questions']:
            question_id = question['question_id']
            question_text = question['question_text']
            total_responses = question['total_responses']
            
            for tier1_category, count in question['tier1_summary'].items():
                percentage = round((count / total_responses * 100), 1) if total_responses > 0 else 0.0
                
                rows.append({
                    'Question_ID': question_id,
                    'Question_Text': question_text,
                    'Tier1_Category': tier1_category,
                    'Count': count,
                    'Percentage': percentage,
                    'Total_Responses_Question': total_responses
                })
        
        return pd.DataFrame(rows)

    @staticmethod
    def create_tier2_dataframe(survey_data):
        """Create Tier 2 analysis DataFrame"""
        rows = []
        
        for question in survey_data['survey_questions']:
            question_id = question['question_id']
            question_text = question['question_text']
            total_responses = question['total_responses']
            
            for item in question['tier2_detailed']:
                tier2_category = item['category_name']
                tier1_category = item['tier1_group']
                count = item['count']
                percentage = round((count / total_responses * 100), 1) if total_responses > 0 else 0.0
                
                rows.append({
                    'Question_ID': question_id,
                    'Question_Text': question_text,
                    'Tier1_Category': tier1_category,
                    'Tier2_Category': tier2_category,
                    'Count': count,
                    'Percentage': percentage,
                    'Total_Responses_Question': total_responses
                })
        
        return pd.DataFrame(rows)

    @staticmethod
    def create_professional_pie_chart(question_data, output_path):
        """Create professional pie chart for a single question"""
        
        # Set professional styling to match the reference code
        plt.style.use('default')
        
        # Extract data
        question_id = question_data['question_id']
        question_text = question_data['question_text']
        tier1_data = question_data['tier1_summary']
        # total_responses = question_data['total_responses']
        
        # Filter out zero counts and sort by value (descending)
        filtered_data = {k: v for k, v in tier1_data.items() if v > 0}
        sorted_items = sorted(filtered_data.items(), key=lambda x: x[1], reverse=True)
        
        if not sorted_items:
            print(f"⚠ No data for Question {question_id}, skipping chart")
            return
        
        labels = [item[0] for item in sorted_items]
        values = [item[1] for item in sorted_items]
        percentages = [round((v / sum(values) * 100), 1) for v in values] # [round((v / total_responses * 100), 1) for v in values]
        
        # Professional color palette inspired by the reference code
        professional_colors = [
            '#2E5984',  # Primary blue (matching reference)
            '#4A90A4',  # Secondary blue
            '#7FBBB3',  # Teal
            '#B5E48C',  # Light green
            '#D4A574',  # Warm tan
            '#E07A5F',  # Coral
            '#81B29A',  # Sage green
            '#F2CC8F'   # Light orange
        ]
        
        # Create figure with professional sizing
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Create pie chart with professional styling
        wedges, texts, autotexts = ax.pie(
            values,
            labels=None,  # We'll handle labels in legend
            colors=professional_colors[:len(values)],
            autopct=lambda pct: f'{int(pct/100*sum(values))}\n({pct:.1f}%)', # lambda pct: f'{int(pct/100*total_responses)}\n({pct:.1f}%)',
            startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2},
            textprops={'fontsize': 11, 'fontweight': '600', 'color': 'white'}
        )
        
        # Create professional legend with counts and percentages
        legend_labels = [f'{label}: {value} ({pct}%)' 
                        for label, value, pct in zip(labels, values, percentages)]
        
        ax.legend(wedges, legend_labels,
             title="Categories",
             loc="upper center",
             bbox_to_anchor=(0.5, -0.05),
             ncol=2,
             fontsize=11,
             title_fontsize=12,
             frameon=True,
             fancybox=True,
             shadow=True)
        
        # Professional title styling (matching reference code)
        title = f'Q{question_id}: {question_text}'
        if len(title) > 80:  # Adjust threshold as needed
            # Find a good break point (space) around the middle
            break_point = title.find(' ', len(title)//2)
            if break_point != -1:
                title = title[:break_point] + '\n' + title[break_point+1:]

        ax.set_title(title, fontsize=16, fontweight='700', pad=20, color='#1a1a1a')
            
        # Equal aspect ratio for circular pie
        ax.axis('equal')
        
        # Professional layout with proper spacing (matching reference)
        plt.tight_layout(pad=2.0)

        # Save with high quality (matching reference settings)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white', 
                   edgecolor='none', pad_inches=0.2)
        plt.close()
        
        print(f"✓ Created professional pie chart: {output_path.name}")

    @staticmethod
    def process_unified_data(input_filepath, output_folder='analysis_results'):
        """
        Main function to process unified survey data and generate analysis
        
        Args:
            input_filepath (str): Path to unified JSON file
            output_folder (str): Name of output folder to create
        """
        
        print(f"Processing unified survey data from: {input_filepath}")
        print(f"Output folder: {output_folder}")
        
        # Create output directory structure
        output_path = Path(output_folder)
        output_path.mkdir(exist_ok=True)
        charts_path = output_path / 'charts'
        charts_path.mkdir(exist_ok=True)
        
        # Load data
        survey_data = AnalysisReportGenerator.load_unified_data(input_filepath)
        
        # Create DataFrames
        print("\nCreating analysis DataFrames...")
        tier1_df = AnalysisReportGenerator.create_tier1_dataframe(survey_data)
        tier2_df = AnalysisReportGenerator.create_tier2_dataframe(survey_data)
        
        # Save DataFrames to CSV
        tier1_csv_path = output_path / 'tier1_analysis.csv'
        tier2_csv_path = output_path / 'tier2_analysis.csv'
        
        tier1_df.to_csv(tier1_csv_path, index=False)
        tier2_df.to_csv(tier2_csv_path, index=False)
        
        print(f"✓ Saved Tier 1 analysis: {tier1_csv_path}")
        print(f"✓ Saved Tier 2 analysis: {tier2_csv_path}")
        
        # Generate pie charts for each question
        print(f"\nGenerating pie charts in '{charts_path}' directory...")
        
        for question in survey_data['survey_questions']:
            question_id = question['question_id']
            question_text = question['question_text']
            
            # Create clean filename
            clean_question_text = AnalysisReportGenerator.clean_filename(question_text)
            chart_filename = f"{question_id}_{clean_question_text}.png"
            chart_path = charts_path / chart_filename
            
            # Create pie chart
            AnalysisReportGenerator.create_professional_pie_chart(question, chart_path)
        
        # Summary statistics
        total_questions = len(survey_data['survey_questions'])
        total_tier1_categories = len(tier1_df)
        total_tier2_categories = len(tier2_df)
        
        print(f"\n{'='*50}")
        print("ANALYSIS COMPLETE")
        print(f"{'='*50}")
        print(f"📊 Total Questions Processed: {total_questions}")
        print(f"📋 Tier 1 Analysis Rows: {total_tier1_categories}")
        print(f"📋 Tier 2 Analysis Rows: {total_tier2_categories}")
        print(f"📈 Pie Charts Generated: {total_questions}")
        print(f"📁 Output Location: {output_path.absolute()}")
        print(f"{'='*50}")

# Example usage
if __name__ == "__main__":
    # Process unified data
    AnalysisReportGenerator.process_unified_data(
        input_filepath="other_tools/align_categories/unified_classification_summary_vn.json",
        output_folder="other_tools/analyze_output/outputs/vn"
    )
    
    # You can also process multiple files
    # AnalysisReportGenerator.process_unified_data(
    #     input_filepath="unified_classification_2.json", 
    #     output_folder="ai_readiness_analysis_file2"
    # )