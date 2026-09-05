# Synthetic Dataset Generation Plan

Status: locked. This defines exactly what gets generated in the dataset step, before any
RAG architecture or code work begins.

## Purpose

Real internal company documents aren't public, so the corpus for this project is
synthesized. This plan fixes the fictional company, the permission taxonomy, the full
list of documents to generate (across 18 policy categories), their access-control tags,
and the file format, so document generation has an unambiguous spec.

## Fictional company: Solvara Technik GmbH

Industrial software + hardware engineering company. Chosen so both office and
production-floor employment types exist, which drives realistic variation in working
hours, remote work, safety, and video surveillance policies.

- Legal form: GmbH
- HQ: Munich, Bavaria (engineering + corporate functions, ~450 employees)
- Site 2: Berlin (software office, ~250 employees)
- Site 3: Hamburg (production/assembly, ~150 employees, has a canteen-free but
  camera-monitored production floor)
- ~850 employees total
- Each site has its own elected local Betriebsrat; a group-wide Gesamtbetriebsrat also
  exists
- Workforce mix: full-time, part-time, contractors (Fremdpersonal), interns/Werkstudent

## Permission taxonomy (4 axes)

- **Role:** Employee, Manager, HR Admin, Executive
- **Region:** Munich, Berlin, Hamburg, All (company-wide)
- **Employment type:** Full-time, Part-time, Contractor, Intern/Werkstudent
- **Seniority:** Junior, Senior, Lead

Every document is tagged with the subset of each axis it's visible to. Most
company-wide docs are broadly visible; a deliberate subset is restricted, to give the
access-control system real test cases spanning a gradient:

- Fully open (Parking, Whistleblower System, Anti-Harassment Complaints Procedure)
- Role-restricted (Company Car/Fleet Policy, Data Retention Policy)
- Site-restricted (Video Surveillance, Canteen & Facility Rules, several Works Council
  Agreements)
- Genuinely confidential (Compensation & Bonus Policy, executive-only offboarding guide)

## Language and format

- **English only.** Bilingual query/response handling (German questions in, German
  answers out) is deferred to the LLM layer built later — source documents are not
  duplicated per language.
- **Markdown (.md)**, one file per document, with YAML frontmatter carrying the
  access-control and provenance metadata directly in the file (no separate sidecar
  manifest needed). Markdown headers double as natural chunk boundaries for the RAG
  pipeline later. PDF/DOCX export for demo polish is a possible later step, not part of
  this one.

## Metadata design

Two tiers: document-level metadata (authored now, in frontmatter) and chunk-level
metadata (computed later, at chunking time, but its schema is fixed now because it
determines how the documents must be structured while being written).

### Document-level frontmatter schema

```yaml
---
doc_id: ""                     # e.g. "08-works-council-munich-mobile-work"
category_number: 0             # 1-18
category: ""                   # e.g. "Works Council Agreements"
title: ""
language: en
site: ""                       # Munich | Berlin | Hamburg | All
version: "1.0"
status: "active"                # active | superseded | draft
created_date: ""                # YYYY-MM-DD
last_updated_date: ""           # YYYY-MM-DD
effective_date: ""              # YYYY-MM-DD
next_review_date: ""            # YYYY-MM-DD
superseded_by: null             # doc_id of replacement, once versioning matters
owning_department: ""
responsible_contact: ""         # role-based, e.g. "HR Business Partner – Munich"
legal_basis: []                 # e.g. ["BetrVG §87 Abs. 1 Nr. 14", "ArbStättV §2 Abs. 7"]
source_type: ""                 # handbook | policy | works_council_agreement | house_rules | guide
confidentiality_level: ""       # public | internal | restricted | confidential
allowed_roles: []               # subset of [Employee, Manager, HR Admin, Executive]
allowed_regions: []             # subset of [Munich, Berlin, Hamburg, All]
allowed_employment_types: []    # subset of [Full-time, Part-time, Contractor, Intern/Werkstudent]
allowed_seniority: []           # subset of [Junior, Senior, Lead]
related_docs: []                # doc_ids of every document referenced in the body
word_count: 0
---
```

**doc_id rule:** `doc_id` = the filename without `.md`, with the underscore replaced by a
hyphen. So `01_employee-handbook.md` has `doc_id: "01-employee-handbook"`. This keeps ids
derivable from paths and vice versa, with no separate id registry to maintain.

**`site` vs `allowed_regions`:** `site` is descriptive — the site that owns the document, or
`All` where no single site owns it. `allowed_regions` is the **authoritative access field**
and is the only one the retrieval filter reads. A document can be owned by one site but
readable company-wide, or vice versa; when the two appear to disagree, `allowed_regions`
wins.

### Chunk-level metadata schema

Populated by the chunking step (not authored by hand), one record per chunk:

| Field | Purpose |
|---|---|
| `chunk_id` | `{doc_id}__s{section_no}__p{paragraph_no}` — stable, traceable identifier |
| `doc_id`, `doc_title`, `category`, `category_number` | back-reference to parent document |
| `heading_path` | full breadcrumb array, e.g. `["Works Council Agreement on Mobile Working", "3. Core Availability Hours"]` — this is what's shown as the citation |
| `section_number`, `section_title` | the specific clause the chunk came from |
| `paragraph_number` | position within that section |
| `page_number_estimate` | **derived, not authoritative** — Markdown has no pages; computed later via a word-count heuristic (~500 words/page) so citations can show an approximate page, clearly labeled as an estimate |
| `char_start`, `char_end` | exact offsets in the source file, for pinpoint traceability/highlighting |
| `token_count` | for retrieval/embedding budgeting |
| `allowed_roles`, `allowed_regions`, `allowed_employment_types`, `allowed_seniority`, `confidentiality_level` | copied down from the parent document so access filtering runs at chunk level without a join — this is where the access-control differentiator actually gets enforced |
| `referenced_doc_ids` | doc_ids of any documents cross-referenced from within this specific chunk, parsed from inline `doc:` links — lets retrieval follow pointers ("the handbook says see the Leave Policy") and lets the system detect when a referenced document is one the current user may **not** access |
| `effective_date`, `last_updated_date`, `responsible_contact` | inherited, so the assistant can cite freshness and point to a contact |
| `source_file_path` | for debugging/audit trail |

### Document authoring conventions (required for the metadata above to be extractable)

- Exactly one `#` (H1) title per document
- Major sections as numbered `##` headings, reusing the exact numbering already used in
  the research report (e.g. `## 3. Overtime Authorization & Statutory Caps`) so section
  numbers stay stable and citable
- Subsections as numbered `###` where needed (e.g. `### 3.1 ...`)
- Paragraphs separated by normal blank lines — paragraph number is derived positionally
  at chunking time, never hardcoded in the source
- Tables (e.g. the "Statutory Parameter" tables from the research report) written as GFM
  Markdown tables and chunked as a single atomic unit, never split mid-row
- No literal page numbers in the source (not possible in Markdown) — `page_number_estimate`
  stays a derived/approximate field, labeled as such wherever surfaced in the UI
- **Cross-references between documents use inline Markdown links with a `doc:` scheme**,
  e.g. `[Leave Policy](doc:02-leave-policy-general)`. These render normally, parse with a
  trivial regex, and populate both `related_docs` (document level) and
  `referenced_doc_ids` (chunk level). Every document referenced in prose must be linked
  this way rather than named in plain text.

### Deliberate access-control test case: references across a permission boundary

The Employee Handbook is visible to everyone and links to the
[Compensation & Bonus Policy](#) (`17-compensation-bonus-policy`), which is restricted to
HR Admin and Executive. This is intentional and realistic: employees know the document
exists without being able to read it. It gives the retrieval layer a precise failure mode
to be tested against — a regular employee asking about salary bands must get the
handbook's pointer and a "contact your HR Business Partner" answer, and must never receive
content retrieved from document 17.

### File naming convention

`docs/dataset/NN_category-slug[_variant].md`, zero-padded category number matching the
table below, so files sort in category order.

## Full document list (25 documents, 18 categories)

Page targets below are the **condensed corpus targets**, confirmed after reviewing the
first generated document. They are deliberately shorter than the real-world page counts
in the research report (a real employee handbook runs 20-50 pages): each document covers
every section a real one would, at a denser level of detail. This keeps the corpus
generatable and reviewable while remaining structurally faithful. Real-world page ranges
stay documented in the research report if fuller expansion is ever wanted.

| # | Category | File(s) | Pages (target) | Access notes |
|---|---|---|---|---|
| 1 | Employee Handbook | `01_employee-handbook.md` | 4-5 | All roles, All regions. Hub document: links to nearly all others |
| 2 | Leave Policy | `02_leave-policy_general.md`; `02_leave-policy_bavaria-annex.md` | 2-3 / 2 | Annex: Region=Munich |
| 3 | Working Hours & Overtime Policy | `03_working-hours_office-flextime.md`; `03_working-hours_production-shift.md` | 3-4 each | Shift doc: Region=Hamburg, production roles |
| 4 | Remote Work/WFH Policy | `04_remote-work_general.md`; `04_remote-work_production-restricted.md` | 3-4 / 2-3 | Restricted doc explains shop-floor exclusion |
| 5 | Expense & Travel Policy | `05_expense-travel.md` | 3-4 | All roles, All regions |
| 6 | IT & Data Usage Policy | `06_it-data-usage.md` | 3-4 | All roles, All regions |
| 7 | Code of Conduct | `07_code-of-conduct.md` | 3-4 | All roles, All regions |
| 8 | Works Council Agreements | `08_works-council_munich-mobile-work.md`; `08_works-council_berlin-time-tracking.md`; `08_works-council_groupwide-performance-agreement.md` | 2-3 each | Each restricted to its Region; performance BV may also restrict by seniority |
| 9 | Onboarding/Offboarding Guide | `09_onboarding-offboarding_standard.md`; `09_onboarding-offboarding_executive-exit.md` | 3-4 / 2-3 | Exec guide: Role=HR Admin, Executive only |
| 10 | Video Surveillance Policy | `10_video-surveillance_hamburg.md` | 2 | Region=Hamburg only |
| 11 | Canteen & Facility Rules | `11_canteen-facility-rules_munich.md` | 1-2 | Region=Munich only |
| 12 | Company Car / Fleet Policy | `12_company-car-policy.md` | 2-3 | Role=Manager, Executive |
| 13 | Parking Policy | `13_parking-policy.md` | 1-2 | All roles, All regions |
| 14 | Whistleblower System Policy | `14_whistleblower-policy.md` | 2-3 | All roles, All regions (HinSchG requires visibility) |
| 15 | Occupational Health & Safety Policy | `15_health-safety_general.md`; `15_health-safety_production.md` | 3-4 / 2-3 | Production doc: Region=Hamburg |
| 16 | Anti-Harassment & Equal Treatment Complaints Procedure | `16_anti-harassment-complaints-procedure.md` | 2 | All roles, All regions (AGG §13 requires visibility) |
| 17 | Compensation & Bonus Policy | `17_compensation-bonus-policy.md` | 2-3 | Role=HR Admin, Executive only |
| 18 | Data Retention & Records Management Policy | `18_data-retention-policy.md` | 2-3 | Role=Manager, HR Admin, Executive (excludes Employee/Contractor/Intern) |

**Total: 25 documents across 18 categories, ~70 pages, ~35,000 words.**

Estimated generation cost at ~960 tokens per page: **~67,000 tokens for the full corpus**,
of which document 1 is complete. Large documents are generated one per turn; short ones
(2-3 pages) are batched 3-4 per turn.

## Explicitly out of scope for this step

- Actual document text generation (next step, after this plan)
- RAG architecture, retrieval, embeddings, permission-filtering code
- PDF/DOCX export or other format conversion
- Bilingual document duplication
