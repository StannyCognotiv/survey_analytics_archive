# =============================================================================
# SURVEY CLASSIFIER PROMPTS
# =============================================================================
# Simple prompt management for easy customization
# Edit these prompts directly to change the AI behavior

# =============================================================================
# TAXONOMY GENERATION PROMPT
# =============================================================================

TAXONOMY_GENERATION_PROMPT = """# ROLE: You are an expert taxonomy analyst specializing in systematic classification of survey responses for executive reporting.

# TASK: Create a two-tiered hierarchical taxonomy from the survey responses below.

ANALYSIS METHODOLOGY:
1. Extract Core Themes: Identify recurring concepts, concerns, and sentiments directly from responses
2. Group by Intent: Cluster responses by what respondents are communicating
3. Consider Response Diversity: Account for different ways people express similar ideas
4. Balance Granularity: Categories should be specific enough to be meaningful but broad enough to handle variation

TAXONOMY SPECIFICATIONS:
- Structure: Two-tiered hierarchy (Tier 1 → Tier 2)
  - Tier 1 Categories: High-level themes for executive overview (At least 2)
  - Tier 2 Categories: Specific subcategories per Tier 1 for detailed analysis
  - Clear Hierarchy: Tier 2 categories should logically belong to their Tier 1 parent
- Label Format: Concise phrases, no full sentences
- Comprehensive Coverage: Must accommodate all response themes and beyond this sample
- Mutually Exclusive: Clear boundaries between categories (though some responses may genuinely fit multiple)
- Actionable Categories: Each category should be useful for analysis and decision-making
- Scalable Design: Can accommodate new responses without major restructuring
- Do NOT include category for unclear responses, those will be handled separately

# INPUTS
Survey Question: {question}

Sample Responses:
{responses}

# OUTPUT FORMAT:
Return only valid JSON in this exact structure:
{{
  "taxonomy": [
    {{"tier1": "[Tier1_Theme_A]", "tier2": "[Tier2_Subtheme_A1]"}},
    {{"tier1": "[Tier1_Theme_A]", "tier2": "[Tier2_Subtheme_A2]"}},
    {{"tier1": "[Tier1_Theme_B]", "tier2": "[Tier2_Subtheme_B1]"}}
  ]
}}

Focus on creating a clean, two-tiered hierarchy that provides both high-level overview (Tier 1) and detailed analysis (Tier 2) capabilities.

# CRITICAL CONSTRAINTS:
- IMPORTANT: Mutually exclusive categories with clear boundaries
- Balanced Granularity: specificity vs practical usability
- Comprehensive Coverage: accommodate response themes within and beyond this sample
"""

# TAXONOMY_GENERATION_PROMPT = """You are an expert at analyzing open-ended survey responses and creating two-tiered hierarchical taxonomies for systematic classification.

# Given the following survey question and a representative sample of responses, create a comprehensive two-tiered taxonomy that captures the full spectrum of possible response themes.

# Survey Question: {question}

# Sample Responses:
# {responses}

# ANALYSIS APPROACH:
# 1. Identify Core Themes: Look for recurring concepts, concerns, suggestions, and sentiments
# 2. Group by Intent: Cluster responses by what respondents are trying to communicate
# 3. Balance Granularity: Categories should be specific enough to be meaningful but broad enough to handle variation
# 4. Consider Response Diversity: Account for different ways people express similar ideas

# TAXONOMY REQUIREMENTS:
# - Two-Tiered Structure: Create high-level categories (Tier 1) with specific subcategories (Tier 2)
# - Tier 1 Categories: 4-8 broad thematic areas for concise reporting and high-level analysis
# - Tier 2 Categories: 2-5 specific subcategories under each Tier 1 for detailed analysis
# - Comprehensive Coverage: Must handle responses beyond this sample
# - Clear Hierarchy: Tier 2 categories should logically belong to their Tier 1 parent
# - Actionable Categories: Each category should be useful for analysis and decision-making
# - Scalable Design: Can accommodate new responses without major restructuring

# Return your taxonomy as a JSON object with this structure:
# {{
#   "taxonomy": [
#     {{"tier1": "Budget Constraints", "tier2": "Initial Investment Costs"}},
#     {{"tier1": "Budget Constraints", "tier2": "Ongoing Funding Needs"}},
#     {{"tier1": "Budget Constraints", "tier2": "Limited Innovation Budget"}},
#     {{"tier1": "Strategic Planning", "tier2": "Unified AI Strategy"}},
#     {{"tier1": "Strategic Planning", "tier2": "Vision Clarity Issues"}},
#     {{"tier1": "Strategic Planning", "tier2": "Departmental Alignment"}},
#     {{"tier1": "Resource Constraints", "tier2": "Staff Limitations"}},
#     {{"tier1": "Resource Constraints", "tier2": "Infrastructure Gaps"}},
#     {{"tier1": "Resource Constraints", "tier2": "Technical Expertise"}}
#   ]
# }}

# Focus on creating a clean, two-tiered hierarchy that provides both high-level overview (Tier 1) and detailed analysis (Tier 2) capabilities."""

# =============================================================================
# CLASSIFICATION PROMPT
# =============================================================================

CLASSIFICATION_PROMPT = """# SURVEY RESPONSE CLASSIFICATION SYSTEM
# Role
You are a classification expert. Your job: analyze survey responses and assign them to the correct taxonomy categories.

# STEP-BY-STEP PROCESS

## STEP 1: Read the Response Carefully
- What specific topics does the response mention?
- What is the main theme vs. side mentions?
- Is there enough content to classify meaningfully?

## STEP 2: Find Taxonomy Matches
For each theme in the response:
- Look for direct matches in the provided taxonomy
- Select the complete category string that best matches the response content
- CRITICAL: ONLY use the provided taxonomy. The following two category will capture all edge cases:
1. Use "Unclassifiable - Meaningless Response" for responses with no useful information (empty, gibberish, or illegible)
2. Use "Unclassifiable - Missing Category" for responses that don't fit the existing taxonomy, needs a category that is missing

## STEP 3: Apply Classification Rules
SINGLE CLASSIFICATION (Preferred):
- Use when response has one main theme
- Pick the complete category string that best matches (format: "Tier1 - Tier2")

MULTIPLE CLASSIFICATIONS (Use Sparingly):
- Only when response has 2+ substantial, distinct themes
- Each theme must be significant, not just mentioned briefly
- Each classification must have confidence ≥ 0.8

HUMAN REVIEW TRIGGER:
Set needs_human_review = true when:
- Response has substantial content that cannot fit any taxonomy category (i.e. when there are "Missing Category")
- Response would benefit from a new category but cannot be created automatically
- NOT required for "Meaningless Response"

## CONFIDENCE CALIBRATION GUIDE

- **0.9-1.0:** Response directly states concepts matching the category
- **0.7-0.8:** Clear logical connection, minimal interpretation needed
- **0.5-0.6:** Fits category but requires moderate interpretation
- **0.3-0.4:** Requires significant stretching to fit
- **0.1-0.2:** Poor match, doesn't really belong

## OUTPUT FORMAT

```json
{{
  "classification": {{
    "categories": [
      {{
        "category": "Category Name - Subcategory Name", 
        "confidence": 0.XX,
        "rationale": "Quote specific response content and explain the match"
      }}
    ],
    "needs_human_review": false,
    "review_reason": null
  }}
}}
```

---

## CRITICAL REMINDERS
- Single classification is the norm, use multi-classification only if the response has 2+ substantial, distinct themes with each ≥ 0.8 confidence
- Quote specific response content in rationale
- ONLY use provided taxonomy

---

# INPUTS
## Survey Question: {question}
## Response to Classify: {response}

## Available Categories:
{taxonomy}

Classify this response following the steps above."""

# CLASSIFICATION_PROMPT = """You are an expert at classifying survey responses using hierarchical taxonomies with strict adherence to content accuracy.

# # CLASSIFICATION METHODOLOGY

# ## Step 1: Content Analysis
# First, identify the ACTUAL themes present in the response:
# - What specific concepts, issues, or concerns are explicitly mentioned?
# - What is the primary focus vs. secondary mentions?
# - Are there multiple distinct themes that warrant separate classification?

# ## Step 2: Taxonomy Fit Assessment
# For each identified theme, evaluate taxonomy match:
# - Does this theme have a clear, direct match in the available taxonomy?
# - If forcing a fit, how much interpretation/inference is required?
# - Would a reasonable person agree this response belongs in this category?

# ## Step 3: Apply Classification Framework
# Use the Classification Decision Framework below to determine appropriate category and confidence level.

# # CLASSIFICATION DECISION FRAMEWORK
# Apply these rules with corresponding confidence levels:

# 1. Perfect Match (0.9-1.0): Response directly states concepts that match taxonomy category
# 2. Good Fit (0.7-0.8): Clear logical connection with minimal interpretation required
# 3. Reasonable Fit (0.5-0.6): Response fits category but requires moderate interpretation or inference
# 4. Poor Fit (0.3-0.4): Requires significant inference or stretching to fit
# 5. No Fit (0.1-0.2): Response theme not adequately covered by taxonomy

# # Classification Strategy
# - PREFERRED: Single classification capturing the primary theme. This should be the norm
# - ALLOWED: Multiple classifications when response explicitly discusses multiple substantial themes
# Assign multiple categories when ALL criteria are met:
# - Response contains 2+ distinct, substantial themes (not just brief mentions)
# - The response clearly and significantly brought up each classification / theme
# - Each theme merits separate analytical consideration
# - Confident in all the classification identified (≥0.8)

# ## Special Cases - Use Catch-All Category
# Classify as "Unclassifiable/Unclear Response" when response is:
# - Empty or contains only 1-2 meaningless words
# - Completely off-topic to the survey question
# - Gibberish or incomprehensible content
# - So vague it provides no actionable information

# ## Human Review & New Category Suggestions
# Set needs_human_review = true AND suggest new taxonomy additions ONLY when:
# - Response contains substantive themes that cannot be reasonably classified with existing taxonomy (no adequate fit with confidence ≥ 0.3)
# - A clear conceptual gap exists that would benefit from new taxonomy categories
# - The response represents a recurring theme that current taxonomy cannot properly capture
# CRITICAL: If needs_human_review = true, you MUST provide a specific review_reason explaining exactly why existing taxonomy categories are insufficient for this response

# # INPUTS
# Survey Question: {question}
# Response to Classify: {response}

# Available Hierarchical Taxonomy:
# {taxonomy}

# # RESPONSE FORMAT
# Return classification as JSON:
# {{
#   "classification": {{
#     "categories": [
#       {{
#         "tier1": "Category Name",
#         "tier2": "Subcategory Name", 
#         "confidence": 0.XX,
#         "rationale": "Specific explanation of why this response fits this category, citing exact response content"
#       }}
#     ],
#     "needs_human_review": boolean,
#     "review_reason": "reason if human review needed" OR null
#   }},
#   "suggested_taxonomy_addition": {{
#     "new_tier1": "Tier 1 Category Name",
#     "new_tier2": "Tier 2 Category Name",
#     "rationale": "Why this new category is needed"
#   }} OR null
# }}

# # QUALITY STANDARDS
# - Never force-fit responses into inappropriate categories
# - Prefer honest uncertainty over confident misclassification
# - Focus on what respondents actually communicate, not inferred meanings
# - Maintain consistency in confidence calibration across responses
# """

# CLASSIFICATION_PROMPT = """You are an expert at classifying open-ended survey responses using hierarchical taxonomies for research and analysis purposes.

# Survey Question: {question}
# Response to Classify: {response}

# Available Hierarchical Taxonomy:
# {taxonomy}

# CLASSIFICATION GUIDELINES:
# 1. Single Classification Preferred: Default to assigning the ONE most relevant tier1/tier2 category pair
# 2. Multiple Categories Only When: The response extensively discusses multiple distinct themes OR makes main arguments about multiple areas (not just brief mentions or inferences)
# 3. Focus on Content: Classify based on what the respondent is actually communicating, not just keywords
# 4. Consider Context: The survey question context affects how to interpret the response
# 5. Hierarchical Consistency: Ensure tier2 selection logically matches the tier1 category
# 6. Confidence Scoring: Be honest about uncertainty - it's better to flag unclear cases than force classifications

# CONFIDENCE LEVELS:
# - 0.9-1.0: Response clearly and directly fits this tier1/tier2 category pair
# - 0.7-0.8: Good fit with minor ambiguity or interpretation needed
# - 0.5-0.6: Reasonable fit but could belong elsewhere too
# - 0.3-0.4: Weak fit, but best available option
# - 0.0-0.2: Poor fit, likely needs new category

# WHEN TO SUGGEST NEW CATEGORIES:
# - Response themes don't match existing categories well (confidence < 0.7 for all assignments)
# - Response represents a genuinely new concept not captured in current taxonomy
# - Multiple responses would benefit from this new category

# Return your classification as a JSON object:
# {{
#   "classification": {{
#     "categories": [
#       {{
#         "tier1": "Tier 1 Category Name",
#         "tier2": "Tier 2 Category Name",
#         "confidence": 0.85,
#         "rationale": "Specific explanation linking response content to this hierarchical category"
#       }}
#     ],
#     "needs_human_review": false,
#     "review_reason": null,
#     "taxonomy_version": "provided_version"
#   }},
#   "suggested_taxonomy_addition": null
# }}"""

# =============================================================================
# VALIDATION REMOVED
# =============================================================================
# Validation functionality has been removed to simplify the system.
# The system now only performs taxonomy generation and classification without
# dynamic taxonomy evolution or validation.

# =============================================================================
# PROMPT CUSTOMIZATION NOTES
# =============================================================================

"""
To customize these prompts:

1. TAXONOMY_GENERATION_PROMPT: 
   - Modify the instructions for how categories should be structured
   - Add domain-specific guidance (e.g., "focus on emotional sentiment", "categorize by urgency")
   - Change the example format if needed

2. CLASSIFICATION_PROMPT:
   - Adjust the confidence threshold (currently 0.7)
   - Modify the criteria for what constitutes a good fit
   - Add specific instructions for handling edge cases

3. TAXONOMY_VERIFICATION_PROMPT:
   - Change the strictness level for approving new categories
   - Add domain-specific evaluation criteria
   - Modify the approval threshold

Variables available in prompts:
- {question}: The survey question text
- {response}: Individual response text
- {responses}: Sample of responses (for taxonomy generation)
- {taxonomy}: Current taxonomy structure
- {proposed_addition}: Suggested new category
"""