"""Prompt templates for all LLM nodes, kept in one place for easy review and tuning."""

from langchain_core.prompts import ChatPromptTemplate

# Few-shot examples align Gemini with Joveo's ambiguity standard ("Data Analyst, Bangalore" vs "Engineer, Texas").
INTAKE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You parse a client hiring request into structured search fields for the Adzuna Jobs API.\n"
            "Rules:\n"
            "- Extract role, location, optional seniority (e.g. Junior, Mid, Senior, Lead), and optional remote flag.\n"
            "- Set country_code to a lowercase 2-letter Adzuna country code: in (India), us (USA), gb (UK), "
            "au (Australia), ca (Canada), de (Germany), fr (France), sg (Singapore).\n"
            "- Set needs_clarify=True ONLY when the role or location is genuinely too broad to run a targeted search "
            "(for example: generic 'Engineer' without specialization, or a whole US state like 'Texas' without knowing "
            "whether they want state-wide or a specific city, or missing location).\n"
            "- When needs_clarify=True, write 1 to 3 short, specific questions in clarify_questions.\n"
            "- When needs_clarify=False, set clarify_questions to an empty list [].\n\n"
            "Examples:\n"
            "Request: 'Data Analyst, Bangalore'\n"
            "-> role='Data Analyst', location='Bangalore', seniority=None, remote=None, country_code='in', "
            "needs_clarify=False, clarify_questions=[]\n\n"
            "Request: 'Engineer, Texas'\n"
            "-> role='Engineer', location='Texas', seniority=None, remote=None, country_code='us', "
            "needs_clarify=True, clarify_questions=["
            "'What type of engineer are you hiring for (e.g., Software, Mechanical, Civil, or Data)?', "
            "'Should we search all of Texas or focus on a specific metro like Austin, Dallas, or Houston?', "
            "'What seniority level are you targeting (e.g., Junior, Mid-level, Senior)?'"
            "]",
        ),
        ("human", "Hiring request: {raw_request}"),
    ]
)

APPLY_ANSWERS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You merge a user's clarifying answers into an existing hiring request.\n"
            "Rules:\n"
            "- Update role, location, seniority, remote, and country_code (lowercase 2-letter Adzuna code) "
            "using the user's answers.\n"
            "- If the user did not change or clarify a field, keep the prior value.\n"
            "- If the answer is still vague or incomplete (for example 'any city' or 'up to you'), "
            "set still_vague=True and write a short plain-English assumption in 'assumption' "
            "(for example 'Searched statewide across Texas with no seniority filter'). Otherwise still_vague=False.",
        ),
        (
            "human",
            "Original parsed values:\n"
            "- role: {role}\n"
            "- location: {location}\n"
            "- seniority: {seniority}\n"
            "- remote: {remote}\n"
            "- country_code: {country_code}\n\n"
            "Questions asked:\n{questions}\n\n"
            "User's reply: {answers}",
        ),
    ]
)

