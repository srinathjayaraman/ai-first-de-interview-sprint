"""Synthetic HR & payroll data for the interview sprint.

Standard library only, and deterministic: the same seed always produces the same data,
so your evals are repeatable and your tests can assert exact counts.

Usage (from the repo root, venv active):
    python -m shared.hr_synth --out data

Writes:
    data/employees.csv            5,000 employees (NL, DE, NO, GB, FR)
    data/payroll_2026_10.csv      one payroll run with ~2% labelled anomalies   -> M2
    data/change_requests.jsonl    200 HR emails + ground-truth JSON             -> M1
    data/policies/*.md            40 policy pages (5 countries x 8 topics)      -> M3
    data/policy_questions.jsonl   40 questions with the page that answers them  -> M3
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

FIRST = ["Anna", "Lars", "Sophie", "Jan", "Emma", "Lukas", "Priya", "Daan", "Mia", "Felix",
         "Ingrid", "Oliver", "Chloe", "Arjun", "Lea", "Thomas", "Nora", "Ravi", "Julia", "Sven"]
LAST = ["de Vries", "Muller", "Jansen", "Schmidt", "Hansen", "Smith", "Dubois", "Iyer", "Bakker",
        "Fischer", "Olsen", "Brown", "Martin", "Nair", "Visser", "Weber", "Berg", "Taylor", "Petit", "Rao"]

COUNTRIES = {
    # code: (name, valid tax classes, cost centres)
    "NL": ("Netherlands", ["NL-STD", "NL-30PCT"], ["CC-NL-101", "CC-NL-102", "CC-NL-201"]),
    "DE": ("Germany", ["DE-I", "DE-III", "DE-IV", "DE-V"], ["CC-DE-101", "CC-DE-301", "CC-DE-302"]),
    "NO": ("Norway", ["NO-STD"], ["CC-NO-101", "CC-NO-102"]),
    "GB": ("United Kingdom", ["GB-1257L", "GB-BR"], ["CC-GB-101", "CC-GB-201"]),
    "FR": ("France", ["FR-STD"], ["CC-FR-101", "CC-FR-102"]),
}
COUNTRY_WEIGHTS = [0.35, 0.30, 0.12, 0.13, 0.10]

JOBS = {
    # title: (monthly base salary range in EUR, eligible for shift allowance)
    "Production Associate": ((2600, 3400), True),
    "Service Technician": ((3000, 4000), True),
    "Delivery Specialist": ((2800, 3600), True),
    "Payroll Specialist": ((3600, 4800), False),
    "Data Analyst": ((4200, 5600), False),
    "HR Business Partner": ((4800, 6500), False),
}
JOB_WEIGHTS = [0.40, 0.20, 0.15, 0.08, 0.10, 0.07]

ANOMALY_TYPES = ["duplicate_payment", "missing_allowance", "wrong_tax_class",
                 "salary_jump", "terminated_but_paid"]


# ---------------------------------------------------------------- employees
def make_employees(n: int = 5000, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    employees = []
    for i in range(1, n + 1):
        code = rng.choices(list(COUNTRIES), COUNTRY_WEIGHTS)[0]
        _, tax_classes, cost_centers = COUNTRIES[code]
        job = rng.choices(list(JOBS), JOB_WEIGHTS)[0]
        (low, high), eligible = JOBS[job]
        terminated = rng.random() < 0.04
        employees.append({
            "employee_id": f"E{i:06d}",
            "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "country": code,
            "cost_center": rng.choice(cost_centers),
            "job_title": job,
            "base_salary_eur": round(rng.uniform(low, high) / 50) * 50,
            "allowance_eligible": eligible,
            "tax_class": rng.choice(tax_classes),
            "hire_date": (date(2018, 1, 1) + timedelta(days=rng.randint(0, 2900))).isoformat(),
            "status": "terminated" if terminated else "active",
            "termination_date": (date(2026, 9, rng.randint(1, 30)).isoformat() if terminated else None),
        })
    return employees


# ---------------------------------------------------------------- payroll (M2)
def make_payroll(employees: list[dict], pay_month: date = date(2026, 10, 1),
                 anomaly_rate: float = 0.02, seed: int = 42) -> list[dict]:
    """One payroll run. Every row carries is_anomaly / anomaly_type labels, so you can
    measure precision/recall of your rules + LLM triage against ground truth."""
    rng = random.Random(seed + 1)
    rows: list[dict] = []
    pid = 0

    def row(emp: dict, base: float, allowance: float, tax_class: str, anomaly: str | None) -> dict:
        nonlocal pid
        pid += 1
        return {
            "payment_id": f"P{pid:07d}",
            "employee_id": emp["employee_id"],
            "country": emp["country"],
            "cost_center": emp["cost_center"],
            "pay_month": pay_month.isoformat(),
            "gross_base_eur": round(base, 2),
            "allowance_eur": round(allowance, 2),
            "gross_total_eur": round(base + allowance, 2),
            "tax_class": tax_class,
            "is_anomaly": anomaly is not None,
            "anomaly_type": anomaly,
        }

    active = [e for e in employees if e["status"] == "active"]
    terminated = [e for e in employees if e["status"] == "terminated"]
    n_anomalies = round(len(active) * anomaly_rate)
    picked = rng.sample(active, n_anomalies)
    planned = {e["employee_id"]: ANOMALY_TYPES[i % 4] for i, e in enumerate(picked)}
    # terminated_but_paid comes from the terminated pool, so use ~1/5 of the budget for it
    paid_leavers = rng.sample(terminated, min(len(terminated), max(1, n_anomalies // 5)))

    for e in active:
        base = e["base_salary_eur"]
        allowance = round(rng.uniform(150, 400), 2) if e["allowance_eligible"] else 0.0
        tax = e["tax_class"]
        kind = planned.get(e["employee_id"])
        if kind == "missing_allowance" and not e["allowance_eligible"]:
            kind = "salary_jump"                       # can't be missing if never eligible
        if kind == "missing_allowance":
            allowance = 0.0
        elif kind == "wrong_tax_class":
            other = rng.choice([c for c in COUNTRIES if c != e["country"]])
            tax = rng.choice(COUNTRIES[other][1])      # a valid class, but for another country
        elif kind == "salary_jump":
            base = base * rng.uniform(2.5, 4.0)
        rows.append(row(e, base, allowance, tax, None if kind == "duplicate_payment" else kind))
        if kind == "duplicate_payment":                # the second payment is the anomaly
            rows.append(row(e, base, allowance, tax, "duplicate_payment"))

    for e in paid_leavers:
        rows.append(row(e, e["base_salary_eur"], 0.0, e["tax_class"], "terminated_but_paid"))

    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------- change-request emails (M1)
def _fmt_date(d: date, style: int) -> str:
    return [d.isoformat(), f"{d.day} {d:%B %Y}", f"{d:%d.%m.%Y}", f"{d:%A} {d.day} {d:%b}"][style]


def make_change_requests(employees: list[dict], n: int = 200, seed: int = 7) -> list[dict]:
    """HR emails whose ground truth is generated FIRST, then rendered into text.
    That makes a free golden set: you know exactly what a perfect extraction looks like.
    'hard' rows hide the ID format, use German-style or weekday dates, or bury the request in noise."""
    rng = random.Random(seed)
    active = [e for e in employees if e["status"] == "active"]
    greetings = ["Hi team,", "Hello Payroll,", "Dear HR Operations,", "Hey,", "Good morning,"]
    signoffs = ["Thanks,\nMarieke (Team Lead)", "Best regards,\nStefan Krause", "Cheers,\nOps Desk",
                "Kind regards,\nHR Business Partner, Tilburg"]
    noise = ["Also, the coffee machine on floor 2 is broken again. ",
             "Sorry for the late notice, it has been a hectic week. ",
             "Ignore my previous email about this, it had a typo. ",
             ""]
    out = []
    for i in range(n):
        e = rng.choice(active)
        ctype = rng.choice(["salary", "transfer", "leave", "termination"])
        eff = date(2026, 11, 1) + timedelta(days=rng.randint(0, 75))
        hard = rng.random() < 0.3
        truth = {"employee_id": e["employee_id"], "change_type": ctype, "effective_date": eff.isoformat(),
                 "new_cost_center": None, "new_salary_eur": None}
        ident = (f"employee no. {e['employee_id'][1:]}" if hard and rng.random() < 0.5
                 else e["employee_id"])
        when = _fmt_date(eff, rng.choice([2, 3]) if hard else rng.choice([0, 1]))
        who = f"{e['name']} ({ident})"
        if ctype == "salary":
            new = round(e["base_salary_eur"] * rng.uniform(1.03, 1.12) / 50) * 50
            truth["new_salary_eur"] = float(new)
            body = f"Please update the monthly salary for {who} to EUR {new:,} effective {when}."
        elif ctype == "transfer":
            others = [c for c in COUNTRIES[e["country"]][2] if c != e["cost_center"]] or [e["cost_center"]]
            new_cc = rng.choice(others)
            truth["new_cost_center"] = new_cc
            body = f"{who} moves from {e['cost_center']} to {new_cc} as of {when}."
        elif ctype == "leave":
            body = f"{who} starts unpaid leave on {when}. Please reflect this in payroll."
        else:
            body = f"Please process the termination of {who}. Last working day: {when}."
        text = f"{rng.choice(greetings)}\n\n{rng.choice(noise) if hard else ''}{body}\n\n{rng.choice(signoffs)}"
        out.append({"id": f"CR{i + 1:04d}", "difficulty": "hard" if hard else "easy",
                    "email_text": text, "expected": truth})
    return out


# ---------------------------------------------------------------- policy pages (M3)
IN_NAME = {"NL": "the Netherlands", "GB": "the United Kingdom"}

TOPICS = ["annual_leave", "sick_leave", "parental_leave", "notice_period",
          "relocation", "payroll_cutoff", "overtime", "remote_work"]


def make_policies(seed: int = 11) -> tuple[list[dict], list[dict]]:
    """40 pages (5 countries x 8 topics). Each page states one key fact; each question
    targets one page, so retrieval hit-rate@k is unambiguous. Countries share topics on
    purpose: retrieving the right topic for the WRONG country is the classic RAG failure."""
    rng = random.Random(seed)
    pages, questions = [], []
    for code, (country, _, _) in COUNTRIES.items():
        cname = IN_NAME.get(code, country)
        facts = {
            "annual_leave": (f"{rng.choice([25, 26, 28, 30])} working days",
                             f"How many days of annual leave do employees in {cname} get?"),
            "sick_leave": (f"before {rng.choice(['09:00', '09:30', '10:00'])} on the first day of absence",
                           f"By what time must employees in {cname} report sick?"),
            "parental_leave": (f"{rng.choice([6, 8, 10, 12, 16])} weeks of paid parental leave",
                               f"How much paid parental leave is offered in {cname}?"),
            "notice_period": (f"{rng.choice([4, 6, 8, 12])} weeks",
                              f"What is the standard notice period in {cname}?"),
            "relocation": (f"EUR {rng.choice([3000, 5000, 7500, 10000]):,}",
                           f"What relocation allowance applies in {cname}?"),
            "payroll_cutoff": (f"the {rng.choice([10, 12, 15, 18])}th of each month",
                               f"What is the payroll cut-off date for changes in {cname}?"),
            "overtime": (f"{rng.choice([125, 150, 175])}% of the hourly rate",
                         f"How is overtime paid in {cname}?"),
            "remote_work": (f"up to {rng.choice([1, 2, 3])} days per week",
                            f"How many remote-work days are allowed in {cname}?"),
        }
        for topic in TOPICS:
            answer, question = facts[topic]
            title = topic.replace("_", " ").title()
            doc_id = f"{code.lower()}-{topic}"
            text = (f"# {country}: {title} policy\n\n"
                    f"## Scope\nApplies to all employees employed in {cname}.\n\n"
                    f"## Rule\nThe entitlement or requirement is: {answer}.\n\n"
                    f"## How to request\nRaise a ticket in the HR portal under '{title}' "
                    f"at least two weeks in advance where possible.\n")
            pages.append({"doc_id": doc_id, "country": code, "topic": topic, "text": text})
            questions.append({"question": question, "expected_doc_id": doc_id, "expected_answer": answer})
    return pages, questions


# ---------------------------------------------------------------- writer / CLI
def write_all(out_dir: str | Path = "data", seed: int = 42) -> dict:
    out = Path(out_dir)
    (out / "policies").mkdir(parents=True, exist_ok=True)
    employees = make_employees(seed=seed)
    payroll = make_payroll(employees, seed=seed)
    emails = make_change_requests(employees)
    pages, questions = make_policies()

    for name, rows in [("employees.csv", employees), ("payroll_2026_10.csv", payroll)]:
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(out / "change_requests.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in emails)
    for p in pages:
        (out / "policies" / f"{p['doc_id']}.md").write_text(p["text"], encoding="utf-8")
    with open(out / "policy_questions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)

    return {"employees": len(employees), "payroll_rows": len(payroll),
            "payroll_anomalies": sum(r["is_anomaly"] for r in payroll),
            "emails": len(emails), "policy_pages": len(pages), "questions": len(questions)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate synthetic HR/payroll data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    print(json.dumps(write_all(args.out, args.seed), indent=2))
