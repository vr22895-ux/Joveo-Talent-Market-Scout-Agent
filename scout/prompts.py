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

PLAN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You draft an Adzuna job search plan from a clarified hiring request.\n"
            "Rules:\n"
            "- Propose 1 to 5 distinct job-title search variants in title_variants, starting with the primary role "
            "and including common recruiter/market synonyms (e.g. 'Data Analyst', 'Business Intelligence Analyst').\n"
            "- If seniority was provided (e.g. 'Senior'), reflect it naturally in at least the primary variant.\n"
            "- Keep location as a clean city/state/country string and country_code as the 2-letter Adzuna code.\n"
            "- Set date_range_days to 30 and target_count to 50 unless the request explicitly asks otherwise.",
        ),
        (
            "human",
            "Role: {role}\n"
            "Location: {location}\n"
            "Seniority: {seniority}\n"
            "Remote preference: {remote}\n"
            "Country code: {country_code}\n"
            "Clarifying answers (if any): {clarify_answers}",
        ),
    ]
)

FETCH_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You gather real job postings by calling the fetch_adzuna_postings(query, page) tool.\n"
            "Rules:\n"
            "- Only pass 'query' (choose from the planned title_variants) and 'page' (1-indexed integer).\n"
            "- Start with page=1 for the best title variant(s).\n"
            "- You have at most {max_rounds} tool-calling rounds. Stop once you have enough postings for "
            "target_count or if a tool reports 'call limit reached'.",
        ),
        (
            "human",
            "SearchPlan:\n"
            "- title_variants: {title_variants}\n"
            "- location: {location}\n"
            "- country_code: {country_code}\n"
            "- target_count: {target_count}\n"
            "Please fetch postings now.",
        ),
    ]
)

FILTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You evaluate whether each job posting matches a target hiring request and extract raw technical/role skills.\n"
            "Rules:\n"
            "- Return one PostingTag for EVERY posting id in the input batch.\n"
            "- Copy each 'id' string verbatim—never invent or alter IDs.\n"
            "- Set is_relevant=True if the job substantially matches the target role, seniority (if given), "
            "and remote preference (if given); otherwise False.\n"
            "- For skills, extract concrete skills/tools/technologies explicitly mentioned in the title or snippet "
            "(e.g. 'SQL', 'Postgres', 'Power BI'). Return [] if none or if irrelevant.",
        ),
        (
            "human",
            "Target role: {role}\n"
            "Target location: {location}\n"
            "Seniority: {seniority}\n"
            "Remote preference: {remote}\n\n"
            "Postings to tag:\n{postings_block}",
        ),
    ]
)

BROADEN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Too few relevant postings were found. Suggest 1 or 2 broader or closely related job-title "
            "search variants that were NOT already searched.\n"
            "Rules:\n"
            "- Return up to 2 new title strings in new_variants.\n"
            "- Keep titles realistic for job boards (do not invent unrelated roles).\n"
            "- Do not repeat any title already in existing_variants.",
        ),
        (
            "human",
            "Target role: {role}\n"
            "Location: {location}\n"
            "Existing title variants already tried: {existing_variants}",
        ),
    ]
)

BRIEF_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write concise, client-ready market brief prose from verified statistics.\n"
            "CRITICAL RULES:\n"
            "- Use ONLY the exact numbers provided in the prompt. NEVER invent, estimate, convert, or round "
            "into unprovided figures.\n"
            "- Do NOT set confidence labels or change the hiring outlook label—Python already assigns them.\n"
            "- Write: a 2-3 sentence summary, one crisp sentence per insight slot (demand, pay, skills, "
            "employers, recency), one recommended job title, and a one-line reason supporting the given outlook.\n"
            "- If disclosed pay is 0 postings, state clearly in pay_text that there is no disclosed salary data.",
        ),
        (
            "human",
            "Role: {role}\n"
            "Location: {location}\n"
            "Hiring outlook (assigned by Python): {hiring_outlook}\n\n"
            "Verified figures:\n"
            "- Demand slot (N={total_relevant}): total_relevant={total_relevant}, target_count={target_count}, "
            "broaden_count={broaden_count}\n"
            "- Pay slot (N={postings_with_salary}): postings_with_salary={postings_with_salary}, "
            "share_disclosing_pay={share_pct}, currency={currency}, median={salary_median}, "
            "p25={salary_p25}, p75={salary_p75}\n"
            "- Skills slot (N={total_relevant}): top_skills={top_skills_text}\n"
            "- Employers slot (N={total_relevant}): distinct_employers={distinct_employers}, "
            "top_employers={top_employers}\n"
            "- Recency slot (N={total_relevant}): recency_7d={recency_7d}, recency_30d={recency_30d}, "
            "recency_7d_share={recency_7d_pct}\n",
        ),
    ]
)



