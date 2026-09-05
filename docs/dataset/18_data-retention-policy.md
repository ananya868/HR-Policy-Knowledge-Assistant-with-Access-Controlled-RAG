---
doc_id: "18-data-retention-policy"
category_number: 18
category: "Data Retention & Records Management Policy"
title: "Data Retention & Records Management Policy"
language: en
site: "All"
version: "3.3"
status: "active"
created_date: "2022-05-30"
last_updated_date: "2025-11-04"
effective_date: "2025-12-01"
next_review_date: "2027-12-01"
superseded_by: null
owning_department: "Data Protection Officer / Legal & Compliance / IT"
responsible_contact: "Data Protection Officer (Munich HQ)"
legal_basis:
  - "General Data Protection Regulation (GDPR / DSGVO) Art. 5 Abs. 1 lit. e, Art. 17"
  - "Bundesdatenschutzgesetz (BDSG) § 26"
  - "Handelsgesetzbuch (HGB) § 257"
  - "Abgabenordnung (AO) § 147"
  - "Arbeitszeitgesetz (ArbZG) § 16 Abs. 2"
  - "Hinweisgeberschutzgesetz (HinSchG) § 11"
source_type: "policy"
confidentiality_level: "restricted"
allowed_roles: ["Manager", "HR Admin", "Executive"]
allowed_regions: ["All"]
allowed_employment_types: ["Full-time", "Part-time"]
allowed_seniority: ["Junior", "Senior", "Lead"]
related_docs:
  - "05-expense-travel"
  - "06-it-data-usage"
  - "08-works-council-berlin-time-tracking"
  - "09-onboarding-offboarding-standard"
  - "10-video-surveillance-hamburg"
  - "14-whistleblower-policy"
word_count: 1210
---

# Data Retention & Records Management Policy

**Access note.** This policy is restricted to Manager, HR Admin, and Executive roles, since it
governs record-keeping duties that attach to those roles. Employees wishing to understand what
happens to their own personal data should contact the Data Protection Officer, who will answer
any request under Articles 15 to 21 GDPR regardless of role.

## 1. Purpose & Principle

Article 5 Paragraph 1 lit. e GDPR requires that personal data is kept in a form permitting
identification for no longer than necessary. Two failure modes follow from this, and both carry
consequences.

- **Keeping data too long** is a data protection breach, expands the impact of any security
  incident, and increases discovery exposure in litigation.
- **Deleting data too early** breaches statutory retention duties under commercial and tax law
  and destroys evidence we may need to defend a claim.

This policy resolves the tension by fixing a retention period for each record category, so that
deletion is a scheduled process rather than an individual judgement call.

## 2. Retention Schedule

Periods run from the end of the calendar year in which the record was created or the
relationship ended, unless stated otherwise.

| Record Category | Retention Period | Basis |
|---|---|---|
| Payroll records, wage tax records | 10 years | § 147 AO, § 257 HGB |
| Accounting records, invoices, travel expense claims and receipts | 10 years | § 147 AO, GoBD |
| Employment contracts and amendments | 10 years after the end of employment | Limitation and evidence |
| Digital personnel file, general content | 3 years after the end of employment | § 26 BDSG, necessity principle |
| Warnings (Abmahnungen) | 3 years, then removed on request where no repetition | Case law on personnel file entries |
| Application documents, rejected candidates | 6 months after rejection | § 15 Abs. 4 AGG (2-month claim window) plus buffer |
| Application documents, talent pool | 12 months, with the candidate's explicit consent | Art. 6 Abs. 1 lit. a GDPR |
| Working time records | 2 years | § 16 Abs. 2 ArbZG |
| Time recording system data, Berlin site | 24 months | [Works Council Agreement (Berlin)](doc:08-works-council-berlin-time-tracking) |
| Video surveillance footage, Hamburg site | **72 hours** | [Video Surveillance Policy (Hamburg)](doc:10-video-surveillance-hamburg) |
| Whistleblower case records | 3 years after conclusion | § 11 HinSchG |
| AGG complaint records | 3 years after conclusion | Limitation, held separately from the personnel file |
| Occupational health examination records | Per ArbMedVV, generally until the end of employment; up to 40 years for defined hazardous exposures | ArbMedVV, GefStoffV |
| First aid records (Verbandbuch) | 5 years | DGUV Vorschrift 1 |
| Accident reports to the accident insurer | 5 years | § 193 SGB VII |
| IT security and authentication logs | 90 days, extended only for an active incident | Art. 32 GDPR, necessity |
| Email mailboxes of departed employees | 90 days, then deletion after handover | Necessity, with the departing employee informed |
| Works council agreements and minutes | Permanently while in force, then 10 years | BetrVG |
| Target agreements and performance assessments | 3 years after the assessment year | Group works council agreement |
| Executive separation negotiation files | Until expiry of the limitation period, then deleted | Held in the restricted HR area |

Where two periods apply to the same record, the **longer** applies. Where a record contains
categories with different periods, it is either split or retained for the longest applicable
period, with the reason documented.

## 3. Responsibilities

| Role | Responsibility |
|---|---|
| Data Protection Officer | Owns this schedule, advises on categories, verifies deletion annually |
| IT | Implements automated deletion routines and provides evidence that they ran |
| HR Operations | Personnel file and payroll record management |
| Finance | Accounting and travel record management, per the [Expense & Business Travel Policy](doc:05-expense-travel) |
| Managers | Ensure team records are kept in company systems rather than personal drives, so that scheduled deletion actually reaches them |
| Works Council | Consulted where retention concerns systems capable of monitoring behaviour or performance |

**Records held outside company systems cannot be deleted on schedule.** Local copies on
desktops, personal cloud accounts, private notebooks, and printed documents in desk drawers are
the most common cause of retention failure. Storage rules are set out in the
[IT & Data Usage Policy](doc:06-it-data-usage).

## 4. Deletion Process

Automated deletion runs monthly for categories where the system supports it (time records, logs,
video footage, mailboxes). Categories requiring judgement are reviewed in an annual deletion
run each February, coordinated by the Data Protection Officer with HR, Finance, and IT.

Deletion means irreversible removal, including from backups at the end of the backup rotation
cycle, which is 35 days. Where immediate removal from backups is not technically possible, the
data is blocked from restoration and removed at the next rotation, and this is documented.

Each deletion run produces a record stating the categories processed, the volume, the date, and
the responsible person. These records are themselves retained for three years as evidence of
compliance.

## 5. Legal Hold

Where litigation, an authority investigation, or an internal investigation is pending or
reasonably anticipated, scheduled deletion is **suspended** for the affected records.

A legal hold is issued in writing by Legal & Compliance, names the custodians and the record
categories, and is acknowledged by each custodian. Holds are reviewed quarterly and lifted in
writing once the matter concludes, after which the normal schedule resumes and the retention
clock is not restarted.

Deleting records subject to a hold, including by a routine that was not suspended, may
constitute destruction of evidence. Any suspected failure must be reported to Legal &
Compliance immediately.

## 6. Data Subject Rights

Employees, former employees, applicants, and contractors may request access, rectification,
erasure, restriction, or portability of their personal data under Articles 15 to 21 GDPR, by
contacting the Data Protection Officer. Requests are answered within one month, extendable by
two months for complex cases with notification.

The right to erasure does not override statutory retention duties: where a record must be kept
under tax or commercial law, processing is **restricted** rather than deleted, meaning it is
retained solely for that legal purpose and is not otherwise used.

Managers who receive such a request directly must forward it to the Data Protection Officer the
same day, since the response deadline runs from the date the company first received it, not from
the date it reached the right person.

## 7. Third Parties

Processors handling personal data on our behalf are bound by processing agreements under
Article 28 GDPR that specify deletion or return at the end of the engagement. Confirmation of
deletion is obtained in writing and retained. Offboarding of a processor follows the same
discipline as offboarding an employee, described in the
[Onboarding & Offboarding Guide](doc:09-onboarding-offboarding-standard).

## 8. Review

This schedule is reviewed annually, and immediately where legislation changes. Proposed changes
are assessed by the Data Protection Officer and Legal & Compliance, and are agreed with the
Works Council where they affect co-determined systems.
