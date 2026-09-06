"""Construction of the query-time permission filter.

This is the single place where access control is decided. Everything else in
the retrieval path is ordinary search machinery; this module is the part that
must be correct.

Design rules, in order of importance:

1. The filter is passed *into* the vector search, never applied to its output.
   Content the user may not see is therefore never fetched, never ranked, and
   never placed in the model's context.
2. The four axes compose with AND. Passing on role does not excuse failing on
   region.
3. Absence is denial. `MatchAny` against a missing or empty payload field
   matches nothing, so a chunk indexed without permission tags is unreachable
   rather than public.
4. Only `allowed_regions` has a wildcard ("All"), because a document can be
   company-wide. There is deliberately no wildcard for role, employment type,
   or seniority: a document must name the roles that may read it.
"""

from __future__ import annotations

from qdrant_client import models as qm

from .models import Region, User

# Payload keys that carry access control. Every one of these must be present on
# an indexed chunk and must be indexed as a keyword field in Qdrant.
PERMISSION_PAYLOAD_KEYS = (
    "allowed_roles",
    "allowed_regions",
    "allowed_employment_types",
    "allowed_seniority",
)


def build_permission_filter(user: User) -> qm.Filter:
    """Return the Qdrant filter authorising exactly what `user` may retrieve.

    Each clause reads as "the chunk's allowed_X array contains the user's X".
    They sit in `must`, so all four have to hold.
    """
    return qm.Filter(
        must=[
            qm.FieldCondition(
                key="allowed_roles",
                match=qm.MatchAny(any=[user.role.value]),
            ),
            qm.FieldCondition(
                key="allowed_regions",
                # "All" is the company-wide tag; a Munich user legitimately
                # matches both Munich-tagged and All-tagged content.
                match=qm.MatchAny(any=[user.region.value, Region.ALL.value]),
            ),
            qm.FieldCondition(
                key="allowed_employment_types",
                match=qm.MatchAny(any=[user.employment_type.value]),
            ),
            qm.FieldCondition(
                key="allowed_seniority",
                match=qm.MatchAny(any=[user.seniority.value]),
            ),
        ]
    )


def describe_filter(user: User) -> str:
    """Human-readable rendering of the filter, for the audit log and the UI."""
    return (
        f"allowed_roles ∋ {user.role.value}"
        f" AND allowed_regions ∋ {{{user.region.value}, All}}"
        f" AND allowed_employment_types ∋ {user.employment_type.value}"
        f" AND allowed_seniority ∋ {user.seniority.value}"
    )
