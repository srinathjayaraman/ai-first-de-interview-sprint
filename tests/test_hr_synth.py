"""Unit tests for the synthetic data kit. No LLM calls, so these are fast and run in CI."""
import re
from collections import Counter

from shared.hr_synth import (ANOMALY_TYPES, make_change_requests, make_employees,
                             make_payroll, make_policies)


def test_same_seed_same_data():
    assert make_employees(200, seed=1) == make_employees(200, seed=1)
    assert make_employees(200, seed=1) != make_employees(200, seed=2)


def test_employee_ids_unique_and_well_formed():
    emps = make_employees(1000)
    ids = [e["employee_id"] for e in emps]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"E\d{6}", i) for i in ids)


def test_payroll_has_every_anomaly_type_at_roughly_two_percent():
    rows = make_payroll(make_employees(5000))
    types = Counter(r["anomaly_type"] for r in rows if r["is_anomaly"])
    assert set(types) == set(ANOMALY_TYPES)
    rate = sum(types.values()) / len(rows)
    assert 0.01 < rate < 0.04


def test_duplicate_payment_really_is_a_duplicate():
    rows = make_payroll(make_employees(5000))
    dup_ids = {r["employee_id"] for r in rows if r["anomaly_type"] == "duplicate_payment"}
    per_emp = Counter(r["employee_id"] for r in rows)
    assert all(per_emp[e] == 2 for e in dup_ids)


def test_change_request_ground_truth_is_consistent():
    for cr in make_change_requests(make_employees(500), n=100):
        exp = cr["expected"]
        assert re.fullmatch(r"E\d{6}", exp["employee_id"])
        if exp["change_type"] == "salary":
            assert exp["new_salary_eur"] and exp["new_salary_eur"] > 0
        if exp["change_type"] == "transfer":
            assert exp["new_cost_center"]


def test_every_policy_answer_is_on_its_page():
    pages, questions = make_policies()
    text = {p["doc_id"]: p["text"] for p in pages}
    assert len(pages) == 40 and len(questions) == 40
    for q in questions:
        assert q["expected_answer"] in text[q["expected_doc_id"]]
