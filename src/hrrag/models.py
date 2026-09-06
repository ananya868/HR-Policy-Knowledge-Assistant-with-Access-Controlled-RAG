"""Pydantic models for document metadata and chunk records.

The permission fields on DocumentMetadata are security-critical. They are
deliberately strict: required, non-empty, closed-vocabulary, and with unknown
frontmatter keys forbidden. A document that does not validate is refused at
ingestion rather than indexed with defaults, so a metadata mistake causes a
document to be invisible (annoying) rather than over-shared (a breach).
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


# --------------------------------------------------------------------------
# Closed vocabularies. Any value outside these sets fails validation.
# --------------------------------------------------------------------------


class Role(str, Enum):
    EMPLOYEE = "Employee"
    MANAGER = "Manager"
    HR_ADMIN = "HR Admin"
    EXECUTIVE = "Executive"


class Region(str, Enum):
    MUNICH = "Munich"
    BERLIN = "Berlin"
    HAMBURG = "Hamburg"
    ALL = "All"


class EmploymentType(str, Enum):
    FULL_TIME = "Full-time"
    PART_TIME = "Part-time"
    CONTRACTOR = "Contractor"
    INTERN = "Intern/Werkstudent"


class Seniority(str, Enum):
    JUNIOR = "Junior"
    SENIOR = "Senior"
    LEAD = "Lead"


class Confidentiality(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    RESTRICTED = "restricted"
    CONFIDENTIAL = "confidential"


class SourceType(str, Enum):
    HANDBOOK = "handbook"
    POLICY = "policy"
    WORKS_COUNCIL_AGREEMENT = "works_council_agreement"
    HOUSE_RULES = "house_rules"
    GUIDE = "guide"


class Status(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DRAFT = "draft"


# --------------------------------------------------------------------------
# Document metadata
# --------------------------------------------------------------------------


class DocumentMetadata(BaseModel):
    """Validated frontmatter of a single source document.

    `extra="forbid"` is intentional: a typo such as `allowed_role:` must fail
    loudly as an unknown key rather than silently leaving `allowed_roles`
    unset.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(min_length=1)
    category_number: int = Field(ge=1, le=18)
    category: str = Field(min_length=1)
    title: str = Field(min_length=1)
    language: str = Field(min_length=2)
    site: str = Field(min_length=1)

    version: str = Field(min_length=1)
    status: Status
    created_date: date
    last_updated_date: date
    effective_date: date
    next_review_date: date
    superseded_by: str | None = None

    owning_department: str = Field(min_length=1)
    responsible_contact: str = Field(min_length=1)
    legal_basis: list[str]
    source_type: SourceType
    confidentiality_level: Confidentiality

    # Security-critical. Required and non-empty by design: an empty list is
    # more likely to be an authoring mistake than a deliberate "nobody", and
    # ambiguity here is not acceptable.
    allowed_roles: list[Role] = Field(min_length=1)
    allowed_regions: list[Region] = Field(min_length=1)
    allowed_employment_types: list[EmploymentType] = Field(min_length=1)
    allowed_seniority: list[Seniority] = Field(min_length=1)

    related_docs: list[str]
    word_count: int = Field(ge=0)

    @field_validator(
        "allowed_roles",
        "allowed_regions",
        "allowed_employment_types",
        "allowed_seniority",
    )
    @classmethod
    def _no_duplicates(cls, v: list) -> list:
        if len(set(v)) != len(v):
            raise ValueError("permission list contains duplicate entries")
        return v


# --------------------------------------------------------------------------
# Chunk record
# --------------------------------------------------------------------------


class User(BaseModel):
    """The identity a query is executed as.

    In a real deployment these four attributes come from the company identity
    provider. In the demo they come from a persona picker.

    A user holds exactly one value per axis. In particular a user may not have
    region "All": that value exists only as a document tag meaning "visible at
    every site", and allowing it as a user attribute would silently grant
    cross-site access.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    role: Role
    region: Region
    employment_type: EmploymentType
    seniority: Seniority

    @field_validator("region")
    @classmethod
    def _region_must_be_a_real_site(cls, v: Region) -> Region:
        if v is Region.ALL:
            raise ValueError(
                'region "All" is a document tag, not a user attribute; '
                "a user must belong to exactly one site"
            )
        return v


class Chunk(BaseModel):
    """One retrievable unit of text, carrying its own permission tags.

    Permission fields are copied down from the parent document rather than
    looked up at query time, so the vector store can filter without a join.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    doc_title: str
    category: str
    category_number: int

    # Location within the document
    heading_path: list[str]
    section_number: str | None
    section_title: str | None
    part_index: int = Field(ge=0)

    # Verbatim slice of the source file. `source[char_start:char_end]` must
    # equal `text` exactly; this invariant is asserted in the test suite.
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    # What actually gets embedded: heading breadcrumb prepended to the body so
    # that short sections still carry enough context to be meaningful.
    embed_text: str
    estimated_tokens: int = Field(ge=0)

    # Inherited access control
    allowed_roles: list[Role]
    allowed_regions: list[Region]
    allowed_employment_types: list[EmploymentType]
    allowed_seniority: list[Seniority]
    confidentiality_level: Confidentiality

    # Inherited provenance, so an answer can cite freshness and an owner
    effective_date: date
    last_updated_date: date
    responsible_contact: str
    source_file_path: str

    # Cross-references found in this chunk's own text
    referenced_doc_ids: list[str]
