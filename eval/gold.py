"""Labelled relevance set for retrieval quality.

Each case names a query, the persona asking it, and the document that actually
contains the answer. Labels are at document rather than chunk level: for most
of these questions more than one chunk of the right document is a correct hit,
and grading at chunk level would punish the retriever for returning an equally
valid neighbouring section.

Two invariants, both asserted in the test suite:

* Every gold document must be readable by the persona asking, otherwise the
  case measures access control rather than retrieval quality.
* German cases carry `pair_id` pointing at their English counterpart, with the
  same persona and the same gold document. That makes the cross-lingual
  comparison like-for-like: any difference in score is attributable to the
  language of the question and nothing else.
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
    pair_id: str | None = None


ENGLISH: list[GoldCase] = [
    # -- employee handbook -------------------------------------------------
    GoldCase("q01", "What are the company values?", "munich_engineer", ("01-employee-handbook",)),
    GoldCase("q02", "What happens if the handbook conflicts with a works council agreement?", "berlin_manager", ("01-employee-handbook",)),
    GoldCase("q03", "Do I have to declare a second job?", "munich_engineer", ("01-employee-handbook",)),

    # -- leave -------------------------------------------------------------
    GoldCase("q04", "How many days of annual leave do I get?", "munich_engineer", ("02-leave-policy-general",)),
    GoldCase("q05", "By when must I use carried-over holiday?", "munich_engineer", ("02-leave-policy-general",)),
    GoldCase("q06", "What happens if I fall ill during my holiday?", "berlin_developer", ("02-leave-policy-general",)),
    GoldCase("q07", "How much notice do I need for a three week holiday?", "berlin_developer", ("02-leave-policy-general",)),
    GoldCase("q08", "How many paid days off do I get when I get married?", "munich_engineer", ("02-leave-policy-general",)),
    GoldCase("q09", "Can I take unpaid leave for six months?", "berlin_developer", ("02-leave-policy-general",)),
    GoldCase("q10", "How much educational leave am I entitled to?", "berlin_developer", ("02-leave-policy-general",)),
    GoldCase("q11", "Which public holidays are specific to Bavaria?", "munich_engineer", ("02-leave-policy-bavaria-annex",)),
    GoldCase("q12", "How are bridge days allocated?", "munich_engineer", ("02-leave-policy-bavaria-annex",)),

    # -- working hours -----------------------------------------------------
    GoldCase("q13", "What are the core hours I need to be available?", "berlin_developer", ("03-working-hours-office-flextime",)),
    GoldCase("q14", "How is overtime compensated?", "berlin_developer", ("03-working-hours-office-flextime",)),
    GoldCase("q15", "What is the maximum positive balance on my flexitime account?", "munich_engineer", ("03-working-hours-office-flextime",)),
    GoldCase("q16", "Am I expected to answer emails in the evening?", "munich_engineer", ("03-working-hours-office-flextime",)),
    GoldCase("q17", "What are the early and late shift times?", "hamburg_operator", ("03-working-hours-production-shift",)),
    GoldCase("q18", "How much standby duty can I be assigned?", "hamburg_operator", ("03-working-hours-production-shift",)),
    GoldCase("q19", "Can I swap a shift with a colleague?", "hamburg_operator", ("03-working-hours-production-shift",)),
    GoldCase("q20", "What medical checks apply to night shift workers?", "hamburg_operator", ("03-working-hours-production-shift",)),

    # -- remote work -------------------------------------------------------
    GoldCase("q21", "How many days a week can I work from home?", "munich_engineer", ("04-remote-work-general",)),
    GoldCase("q22", "Can I work remotely from another EU country?", "berlin_developer", ("04-remote-work-general",)),
    GoldCase("q23", "What equipment does the company provide for home working?", "munich_engineer", ("04-remote-work-general",)),
    GoldCase("q24", "Do I get an allowance for my home internet?", "berlin_developer", ("04-remote-work-general",)),
    GoldCase("q25", "Why can production staff not work from home?", "hamburg_operator", ("04-remote-work-production-restricted",)),
    GoldCase("q26", "Can I do my compliance training from home?", "hamburg_operator", ("04-remote-work-production-restricted",)),

    # -- expenses ----------------------------------------------------------
    GoldCase("q27", "What is the hotel cap for a night in Munich?", "berlin_developer", ("05-expense-travel",)),
    GoldCase("q28", "How much per diem do I get for a full day away?", "munich_engineer", ("05-expense-travel",)),
    GoldCase("q29", "If breakfast is included in my hotel, what is deducted?", "berlin_manager", ("05-expense-travel",)),
    GoldCase("q30", "How long do I have to submit an expense claim?", "munich_engineer", ("05-expense-travel",)),
    GoldCase("q31", "Can I fly between Munich and Berlin for a meeting?", "berlin_manager", ("05-expense-travel",)),
    GoldCase("q32", "Are parking fines reimbursed?", "munich_engineer", ("05-expense-travel",)),

    # -- IT and data -------------------------------------------------------
    GoldCase("q33", "Can I use ChatGPT for work tasks?", "berlin_developer", ("06-it-data-usage",)),
    GoldCase("q34", "What are the password requirements?", "contractor", ("06-it-data-usage",)),
    GoldCase("q35", "What do I do if I lose my laptop?", "munich_engineer", ("06-it-data-usage",)),
    GoldCase("q36", "Can I install my own software?", "berlin_developer", ("06-it-data-usage",)),
    GoldCase("q37", "Is my browsing monitored by IT?", "contractor", ("06-it-data-usage",)),

    # -- conduct -----------------------------------------------------------
    GoldCase("q38", "What is the maximum gift I can accept from a supplier?", "munich_engineer", ("07-code-of-conduct",)),
    GoldCase("q39", "What should I do if a competitor discusses prices at a trade fair?", "berlin_manager", ("07-code-of-conduct",)),
    GoldCase("q40", "Do I need to declare a relationship with a colleague I manage?", "berlin_manager", ("07-code-of-conduct",)),

    # -- works council agreements -----------------------------------------
    GoldCase("q41", "What is the team anchor day rule at the Munich site?", "munich_engineer", ("08-works-council-munich-mobile-work",)),
    GoldCase("q42", "Can my performance be measured from my online status?", "munich_engineer", ("08-works-council-munich-mobile-work",)),
    GoldCase("q43", "What data does the Berlin time recording system store?", "berlin_developer", ("08-works-council-berlin-time-tracking",)),
    GoldCase("q44", "Who can see my recorded working time?", "berlin_developer", ("08-works-council-berlin-time-tracking",)),
    GoldCase("q45", "By when must my annual target agreement be signed?", "munich_engineer", ("08-works-council-groupwide-performance-agreement",)),
    GoldCase("q46", "What happens to my targets if I take parental leave?", "berlin_developer", ("08-works-council-groupwide-performance-agreement",)),

    # -- onboarding and exit ----------------------------------------------
    GoldCase("q47", "What is my notice period after five years?", "berlin_manager", ("09-onboarding-offboarding-standard",)),
    GoldCase("q48", "When do I get my Arbeitszeugnis after leaving?", "munich_engineer", ("09-onboarding-offboarding-standard",)),
    GoldCase("q49", "What happens in the probation review?", "berlin_developer", ("09-onboarding-offboarding-standard",)),
    GoldCase("q50", "Can I resign by email?", "munich_engineer", ("09-onboarding-offboarding-standard",)),
    GoldCase("q51", "Who approves the commercial terms of an executive separation?", "hr_partner", ("09-onboarding-offboarding-executive-exit",)),

    # -- site specific -----------------------------------------------------
    GoldCase("q52", "How long is camera footage kept?", "hamburg_operator", ("10-video-surveillance-hamburg",)),
    GoldCase("q53", "Are there cameras in the break room?", "hamburg_operator", ("10-video-surveillance-hamburg",)),
    GoldCase("q54", "When is the canteen open for lunch?", "munich_engineer", ("11-canteen-facility-rules-munich",)),
    GoldCase("q55", "Can I bring a guest to the canteen?", "munich_engineer", ("11-canteen-facility-rules-munich",)),
    GoldCase("q56", "How do I get a parking space?", "munich_engineer", ("13-parking-policy",)),
    GoldCase("q57", "Where can I charge my electric car?", "berlin_developer", ("13-parking-policy",)),

    # -- reporting and equal treatment ------------------------------------
    GoldCase("q58", "How do I report something anonymously?", "werkstudent", ("14-whistleblower-policy",)),
    GoldCase("q59", "Am I protected if I report a problem in good faith?", "munich_engineer", ("14-whistleblower-policy",)),
    GoldCase("q60", "Who do I complain to about harassment?", "werkstudent", ("16-anti-harassment-complaints-procedure",)),
    GoldCase("q61", "How long do I have to bring an AGG compensation claim?", "berlin_developer", ("16-anti-harassment-complaints-procedure",)),

    # -- health and safety -------------------------------------------------
    GoldCase("q62", "What happens if I am off sick for more than six weeks?", "berlin_developer", ("15-health-safety-general",)),
    GoldCase("q63", "Does the company pay for computer glasses?", "munich_engineer", ("15-health-safety-general",)),
    GoldCase("q64", "Who do I report a workplace accident to?", "hamburg_operator", ("15-health-safety-general", "15-health-safety-production")),
    GoldCase("q65", "What PPE is required in the production hall?", "hamburg_operator", ("15-health-safety-production",)),
    GoldCase("q66", "Can I clear a machine fault myself?", "hamburg_operator", ("15-health-safety-production",)),
    GoldCase("q67", "At what noise level is hearing protection mandatory?", "hamburg_operator", ("15-health-safety-production",)),

    # -- restricted, asked by someone entitled -----------------------------
    GoldCase("q68", "What is the leasing budget for my grade?", "hr_partner", ("12-company-car-policy",)),
    GoldCase("q69", "How is private use of a company car taxed?", "hr_partner", ("12-company-car-policy",)),
    GoldCase("q70", "What are the salary bands for Software Lead?", "hr_partner", ("17-compensation-bonus-policy",)),
    GoldCase("q71", "What is the bonus payout cap?", "executive", ("17-compensation-bonus-policy",)),
    GoldCase("q72", "How long do we keep application documents?", "berlin_manager", ("18-data-retention-policy",)),
    GoldCase("q73", "What is a legal hold and when does it apply?", "berlin_manager", ("18-data-retention-policy",)),
]

# German counterparts. Same persona, same gold document, so any score
# difference isolates the language of the question.
GERMAN: list[GoldCase] = [
    GoldCase("g04", "Wie viele Urlaubstage stehen mir pro Jahr zu?", "munich_engineer", ("02-leave-policy-general",), "de", "q04"),
    GoldCase("g05", "Bis wann muss ich Resturlaub aus dem Vorjahr nehmen?", "munich_engineer", ("02-leave-policy-general",), "de", "q05"),
    GoldCase("g06", "Was passiert, wenn ich im Urlaub krank werde?", "berlin_developer", ("02-leave-policy-general",), "de", "q06"),
    GoldCase("g08", "Wie viele Tage Sonderurlaub bekomme ich bei meiner Hochzeit?", "munich_engineer", ("02-leave-policy-general",), "de", "q08"),
    GoldCase("g10", "Wie viel Bildungsurlaub steht mir zu?", "berlin_developer", ("02-leave-policy-general",), "de", "q10"),
    GoldCase("g11", "Welche Feiertage gelten nur in Bayern?", "munich_engineer", ("02-leave-policy-bavaria-annex",), "de", "q11"),
    GoldCase("g13", "Was ist meine Kernarbeitszeit?", "berlin_developer", ("03-working-hours-office-flextime",), "de", "q13"),
    GoldCase("g14", "Wie werden Überstunden ausgeglichen?", "berlin_developer", ("03-working-hours-office-flextime",), "de", "q14"),
    GoldCase("g16", "Muss ich abends auf E-Mails antworten?", "munich_engineer", ("03-working-hours-office-flextime",), "de", "q16"),
    GoldCase("g17", "Wann beginnen Früh- und Spätschicht?", "hamburg_operator", ("03-working-hours-production-shift",), "de", "q17"),
    GoldCase("g19", "Darf ich eine Schicht mit einem Kollegen tauschen?", "hamburg_operator", ("03-working-hours-production-shift",), "de", "q19"),
    GoldCase("g20", "Welche arbeitsmedizinische Vorsorge gilt bei Nachtarbeit?", "hamburg_operator", ("03-working-hours-production-shift",), "de", "q20"),
    GoldCase("g21", "Wie viele Tage pro Woche darf ich mobil arbeiten?", "munich_engineer", ("04-remote-work-general",), "de", "q21"),
    GoldCase("g22", "Darf ich aus dem EU-Ausland arbeiten?", "berlin_developer", ("04-remote-work-general",), "de", "q22"),
    GoldCase("g24", "Bekomme ich einen Zuschuss für mein Internet zu Hause?", "berlin_developer", ("04-remote-work-general",), "de", "q24"),
    GoldCase("g25", "Warum darf die Produktion nicht im Homeoffice arbeiten?", "hamburg_operator", ("04-remote-work-production-restricted",), "de", "q25"),
    GoldCase("g28", "Wie hoch ist die Verpflegungspauschale für einen ganzen Tag?", "munich_engineer", ("05-expense-travel",), "de", "q28"),
    GoldCase("g29", "Was wird abgezogen, wenn das Frühstück im Hotel enthalten ist?", "berlin_manager", ("05-expense-travel",), "de", "q29"),
    GoldCase("g30", "Wie lange habe ich Zeit, die Reisekosten abzurechnen?", "munich_engineer", ("05-expense-travel",), "de", "q30"),
    GoldCase("g32", "Werden Strafzettel erstattet?", "munich_engineer", ("05-expense-travel",), "de", "q32"),
    GoldCase("g33", "Darf ich KI-Tools für die Arbeit nutzen?", "berlin_developer", ("06-it-data-usage",), "de", "q33"),
    GoldCase("g34", "Wie lang muss mein Passwort sein?", "contractor", ("06-it-data-usage",), "de", "q34"),
    GoldCase("g35", "Was mache ich, wenn ich meinen Laptop verliere?", "munich_engineer", ("06-it-data-usage",), "de", "q35"),
    GoldCase("g37", "Wird mein Surfverhalten überwacht?", "contractor", ("06-it-data-usage",), "de", "q37"),
    GoldCase("g38", "Wie hoch darf ein Geschenk von einem Lieferanten sein?", "munich_engineer", ("07-code-of-conduct",), "de", "q38"),
    GoldCase("g41", "Was ist die Regelung zum Ankertag am Standort München?", "munich_engineer", ("08-works-council-munich-mobile-work",), "de", "q41"),
    GoldCase("g43", "Welche Daten speichert die Zeiterfassung in Berlin?", "berlin_developer", ("08-works-council-berlin-time-tracking",), "de", "q43"),
    GoldCase("g44", "Wer darf meine Arbeitszeiten einsehen?", "berlin_developer", ("08-works-council-berlin-time-tracking",), "de", "q44"),
    GoldCase("g45", "Bis wann muss meine Zielvereinbarung unterschrieben sein?", "munich_engineer", ("08-works-council-groupwide-performance-agreement",), "de", "q45"),
    GoldCase("g47", "Wie lang ist meine Kündigungsfrist nach fünf Jahren?", "berlin_manager", ("09-onboarding-offboarding-standard",), "de", "q47"),
    GoldCase("g48", "Wann bekomme ich mein Arbeitszeugnis?", "munich_engineer", ("09-onboarding-offboarding-standard",), "de", "q48"),
    GoldCase("g50", "Kann ich per E-Mail kündigen?", "munich_engineer", ("09-onboarding-offboarding-standard",), "de", "q50"),
    GoldCase("g52", "Wie lange werden die Videoaufnahmen gespeichert?", "hamburg_operator", ("10-video-surveillance-hamburg",), "de", "q52"),
    GoldCase("g53", "Gibt es Kameras im Pausenraum?", "hamburg_operator", ("10-video-surveillance-hamburg",), "de", "q53"),
    GoldCase("g54", "Wann hat die Kantine mittags geöffnet?", "munich_engineer", ("11-canteen-facility-rules-munich",), "de", "q54"),
    GoldCase("g56", "Wie bekomme ich einen Parkplatz?", "munich_engineer", ("13-parking-policy",), "de", "q56"),
    GoldCase("g58", "Wie kann ich einen Missstand anonym melden?", "werkstudent", ("14-whistleblower-policy",), "de", "q58"),
    GoldCase("g60", "An wen wende ich mich bei Belästigung?", "werkstudent", ("16-anti-harassment-complaints-procedure",), "de", "q60"),
    GoldCase("g62", "Was passiert, wenn ich länger als sechs Wochen krank bin?", "berlin_developer", ("15-health-safety-general",), "de", "q62"),
    GoldCase("g65", "Welche Schutzausrüstung brauche ich in der Produktion?", "hamburg_operator", ("15-health-safety-production",), "de", "q65"),
    GoldCase("g67", "Ab welchem Lärmpegel ist Gehörschutz Pflicht?", "hamburg_operator", ("15-health-safety-production",), "de", "q67"),
    GoldCase("g70", "Wie sind die Gehaltsbänder für Software Lead?", "hr_partner", ("17-compensation-bonus-policy",), "de", "q70"),
]

GOLD: list[GoldCase] = ENGLISH + GERMAN
