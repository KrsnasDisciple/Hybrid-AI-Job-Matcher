from dotenv import load_dotenv
from google import genai
from src.schemas import UserPreferences

load_dotenv()
client = genai.Client()

EXTRACTION_PROMPT = """
Extract structured job preferences from the candidate resume and preference message.

Rules:
1. reasoning: Identify explicit negations ("no", "avoid") and exceptions ("except", "unless", "okay if") before populating fields.
2. target_roles: Roles the candidate is targeting.
3. core_skills: Only skills explicitly mentioned in the resume or message.
4. must_be_remote: True only for hard remote/WFH requirements; False for soft preferences ("prefer remote", "nice to have").
5. min_stipend_inr: Minimum monthly stipend as an integer (e.g., "40k" -> 40000, "1L" -> 100000). Use -1 if omitted.
6. unpaid_policy:
   - "strict_forbid": unconditionally rejects unpaid roles.
   - "conditional": rejects unpaid roles except under specific conditions.
   - "allow_all": no restriction on unpaid roles.
7. unpaid_exceptions: Conditions under which unpaid roles are acceptable, else [].
8. excluded_industries: Map excluded domains to the allowed enum values (e.g., "banking/payments" -> "fintech").
9. allowed_company_exceptions: Specific companies allowed despite an industry exclusion.

RESUME:
{resume_text}

MESSAGE:
{user_message}
"""


def extract_preferences(resume_text, user_message):
    prompt = EXTRACTION_PROMPT.format(
        resume_text=resume_text,
        user_message=user_message,
    )
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": UserPreferences.model_json_schema(),
        },
    )
    return UserPreferences.model_validate_json(interaction.output_text)


if __name__ == "__main__":
    sample_resume = (
        "B.Tech student at IIT BHU. Built a Node.js API Gateway with Redis/Lua "
        "and a C++ SQL Query Planner. Skills: C++, Python, Node.js, SQL, Redis."
    )
    test_messages = [
        "Looking for backend or AI internships. WFH only, strictly no banking/payments except Stripe.",
        "Want backend roles paying at least 40k. No unpaid roles unless it's a YC startup.",
        "Open to SDE or ML roles, remote would be nice if possible, avoid edtech.",
    ]

    for i in range(len(test_messages)):
        msg = test_messages[i]
        print(f"Case {i + 1}: {msg}")
        prefs = extract_preferences(sample_resume, msg)
        print(prefs.model_dump())
        print("-" * 60)
