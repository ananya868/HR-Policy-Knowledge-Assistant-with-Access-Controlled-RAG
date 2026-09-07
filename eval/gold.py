"""Labelled relevance set for retrieval quality.

Each case names a query, the persona asking it, and the document that actually
contains the answer. Labels are deliberately at document rather than chunk
level: for most of these questions more than one chunk of the right document
is a correct hit, and grading at chunk level would punish the retriever for
returning an equally valid neighbouring section.

Every gold document must be readable by the persona asking, otherwise the case
would be measuring access control rather than retrieval quality. That property
is asserted in the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GoldCase:
    id: str
    query: str
    persona: str
    gold_docs: tuple[str, ...]
    language: str = "en"


GOLD: list[GoldCase] = [
    # -- leave -------------------------------------------------------------
    GoldCase("q01", "How many days of annual leave do I get?", "munich_engineer", ("02-leave-policy-general",)),
    GoldCase("q02", "By when must I use carried-over holiday?", "munich_engineer", ("02-leave-policy-general",)),
    GoldCase("q03", "What happens if I fall ill during my holiday?", "berlin_developer", ("02-leave-policy-general",)),
    GoldCase("q04", "How much notice do I need for a three week holiday?", "berlin_developer", ("02-leave-policy-general",)),
    GoldCase("q05", "How many paid days off do I get when I get married?", "munich_engineer", ("02-leave-policy-general",)),
    GoldCase("q06", "Which public holidays are specific to Bavaria?", "munich_engineer", ("02-leave-policy-bavaria-annex",)),
    GoldCase("q07", "Wie viele Urlaubstage stehen mir zu?", "munich_engineer", ("02-leave-policy-general",), "de"),

    # -- working hours -----------------------------------------------------
    GoldCase("q08", "What are the core hours I need to be available?", "berlin_developer", ("03-working-hours-office-flextime",)),
    GoldCase("q09", "How is overtime compensated?", "berlin_developer", ("03-working-hours-office-flextime",)),
    GoldCase("q10", "What are the early and late shift times?", "hamburg_operator", ("03-working-hours-production-shift",)),
    GoldCase("q11", "How much standby duty can I be assigned?", "hamburg_operator", ("03-working-hours-production-shift",)),
    GoldCase("q12", "Wie lange ist die Ruhezeit zwischen zwei Schichten?", "hamburg_operator", ("03-working-hours-production-shift",), "de"),

    # -- remote work -------------------------------------------------------
    GoldCase("q13", "How many days a week can I work from home?", "munich_engineer", ("04-remote-work-general",)),
    GoldCase("q14", "Can I work remotely from another EU country?", "berlin_developer", ("04-remote-work-general",)),
    GoldCase("q15", "Why can production staff not work from home?", "hamburg_operator", ("04-remote-work-production-restricted",)),
    GoldCase("q16", "What equipment does the company provide for home working?", "munich_engineer", ("04-remote-work-general",)),

    # -- expenses ----------------------------------------------------------
    GoldCase("q17", "What is the hotel cap for a night in Munich?", "berlin_developer", ("05-expense-travel",)),
    GoldCase("q18", "How much per diem do I get for a full day away?", "munich_engineer", ("05-expense-travel",)),
    GoldCase("q19", "If breakfast is included in my hotel, what is deducted?", "berlin_manager", ("05-expense-travel",)),
    GoldCase("q20", "How long do I have to submit an expense claim?", "munich_engineer", ("05-expense-travel",)),

    # -- IT and data -------------------------------------------------------
    GoldCase("q21", "Can I use ChatGPT for work tasks?", "berlin_developer", ("06-it-data-usage",)),
    GoldCase("q22", "What are the password requirements?", "contractor", ("06-it-data-usage",)),
    GoldCase("q23", "What do I do if I lose my laptop?", "munich_engineer", ("06-it-data-usage",)),

    # -- conduct and reporting --------------------------------------------
    GoldCase("q24", "What is the maximum gift I can accept from a supplier?", "munich_engineer", ("07-code-of-conduct",)),
    GoldCase("q25", "How do I report something anonymously?", "werkstudent", ("14-whistleblower-policy",)),
    GoldCase("q26", "Who do I complain to about harassment?", "werkstudent", ("16-anti-harassment-complaints-procedure",)),
    GoldCase("q27", "Am I protected if I report a problem in good faith?", "munich_engineer", ("14-whistleblower-policy",)),

    # -- onboarding and exit ----------------------------------------------
    GoldCase("q28", "What is my notice period after five years?", "berlin_manager", ("09-onboarding-offboarding-standard",)),
    GoldCase("q29", "When do I get my Arbeitszeugnis after leaving?", "munich_engineer", ("09-onboarding-offboarding-standard",)),
    GoldCase("q30", "What happens in the probation review?", "berlin_developer", ("09-onboarding-offboarding-standard",)),

    # -- site specific -----------------------------------------------------
    GoldCase("q31", "How long is camera footage kept?", "hamburg_operator", ("10-video-surveillance-hamburg",)),
    GoldCase("q32", "When is the canteen open for lunch?", "munich_engineer", ("11-canteen-facility-rules-munich",)),
    GoldCase("q33", "How do I get a parking space?", "munich_engineer", ("13-parking-policy",)),
    GoldCase("q34", "What PPE is required in the production hall?", "hamburg_operator", ("15-health-safety-production",)),

    # -- safety and health -------------------------------------------------
    GoldCase("q35", "What happens if I am off sick for more than six weeks?", "berlin_developer", ("15-health-safety-general",)),
    GoldCase("q36", "Does the company pay for computer glasses?", "munich_engineer", ("15-health-safety-general",)),
    GoldCase("q37", "Who do I report a workplace accident to?", "hamburg_operator", ("15-health-safety-general", "15-health-safety-production")),

    # -- restricted, asked by someone entitled -----------------------------
    GoldCase("q38", "What is the leasing budget for my grade?", "hr_partner", ("12-company-car-policy",)),
    GoldCase("q39", "What are the salary bands for Software Lead?", "hr_partner", ("17-compensation-bonus-policy",)),
    GoldCase("q40", "How long do we keep application documents?", "berlin_manager", ("18-data-retention-policy",)),
]
