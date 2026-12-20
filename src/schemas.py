from typing import Literal
from pydantic import BaseModel

Industry = Literal[
    "fintech",
    "ai_ml",
    "saas",
    "ecommerce",
    "edtech",
    "healthtech",
    "devtools",
    "consulting",
]

UnpaidPolicy = Literal["allow_all", "strict_forbid", "conditional"]


class UserPreferences(BaseModel):
    reasoning: str
    target_roles: list[str]
    core_skills: list[str]
    must_be_remote: bool
    min_stipend_inr: int  # -1 when unspecified
    unpaid_policy: UnpaidPolicy
    unpaid_exceptions: list[str]
    excluded_industries: list[Industry]
    allowed_company_exceptions: list[str]


class MatchExplanation(BaseModel):
    reasoning: str
    passes_exception_check: bool
    matched_skills: list[str]
    why_fit: str
    whats_missing: str
