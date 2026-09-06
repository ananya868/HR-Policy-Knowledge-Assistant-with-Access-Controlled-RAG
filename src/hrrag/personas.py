"""Demo personas.

These stand in for the identity provider that would supply user attributes in
a real deployment. They are chosen to exercise every axis of the permission
model, including the cases where two personas differ on exactly one attribute
so that any difference in results is attributable to that attribute alone.
"""

from __future__ import annotations

from .models import EmploymentType, Region, Role, Seniority, User

PERSONAS: dict[str, User] = {
    # Baseline. Office employee at the Bavarian site.
    "munich_engineer": User(
        user_id="munich_engineer",
        display_name="Lena, Software Engineer (Munich)",
        role=Role.EMPLOYEE,
        region=Region.MUNICH,
        employment_type=EmploymentType.FULL_TIME,
        seniority=Seniority.JUNIOR,
    ),
    # Differs from munich_engineer only by region. Any difference in results
    # between these two is caused by region and nothing else.
    "hamburg_operator": User(
        user_id="hamburg_operator",
        display_name="Tomas, Production Operator (Hamburg)",
        role=Role.EMPLOYEE,
        region=Region.HAMBURG,
        employment_type=EmploymentType.FULL_TIME,
        seniority=Seniority.JUNIOR,
    ),
    "berlin_developer": User(
        user_id="berlin_developer",
        display_name="Ines, Developer (Berlin)",
        role=Role.EMPLOYEE,
        region=Region.BERLIN,
        employment_type=EmploymentType.FULL_TIME,
        seniority=Seniority.JUNIOR,
    ),
    "berlin_manager": User(
        user_id="berlin_manager",
        display_name="Ravi, Engineering Manager (Berlin)",
        role=Role.MANAGER,
        region=Region.BERLIN,
        employment_type=EmploymentType.FULL_TIME,
        seniority=Seniority.SENIOR,
    ),
    # Senior HR: may read the confidential compensation and executive exit docs.
    "hr_partner": User(
        user_id="hr_partner",
        display_name="Silke, HR Business Partner (Munich)",
        role=Role.HR_ADMIN,
        region=Region.MUNICH,
        employment_type=EmploymentType.FULL_TIME,
        seniority=Seniority.SENIOR,
    ),
    # Differs from hr_partner only by seniority. Exists to prove the axes
    # compose with AND: passes the role check on the company car policy but
    # must still fail it on seniority.
    "hr_assistant": User(
        user_id="hr_assistant",
        display_name="Jonas, HR Assistant (Munich)",
        role=Role.HR_ADMIN,
        region=Region.MUNICH,
        employment_type=EmploymentType.FULL_TIME,
        seniority=Seniority.JUNIOR,
    ),
    "executive": User(
        user_id="executive",
        display_name="Dr. Weber, Managing Director (Munich)",
        role=Role.EXECUTIVE,
        region=Region.MUNICH,
        employment_type=EmploymentType.FULL_TIME,
        seniority=Seniority.LEAD,
    ),
    # Narrowest access in the corpus: contractors are excluded from most HR
    # policies but must follow the IT rules.
    "contractor": User(
        user_id="contractor",
        display_name="Marek, External Contractor (Berlin)",
        role=Role.EMPLOYEE,
        region=Region.BERLIN,
        employment_type=EmploymentType.CONTRACTOR,
        seniority=Seniority.SENIOR,
    ),
    "werkstudent": User(
        user_id="werkstudent",
        display_name="Aylin, Werkstudentin (Munich)",
        role=Role.EMPLOYEE,
        region=Region.MUNICH,
        employment_type=EmploymentType.INTERN,
        seniority=Seniority.JUNIOR,
    ),
}


def get(name: str) -> User:
    try:
        return PERSONAS[name]
    except KeyError:
        raise KeyError(f"unknown persona {name!r}; known: {sorted(PERSONAS)}") from None
