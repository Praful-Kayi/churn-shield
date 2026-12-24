#!/usr/bin/env python3
"""ChurnShield budget-constrained offer assignment (PuLP reference MILP).

Maximises expected net incremental value of retention offers subject to a total
campaign budget and at most one offer per customer:

    maximise   sum_i sum_o x[i,o] * (expected_value[i,o] - cost[i,o])
    subject to sum_i sum_o cost[i,o] * x[i,o] <= budget
               sum_o x[i,o] <= 1                    for every customer i
               x[i,o] in {0,1}
               eligibility: uplift_i >= min_uplift and churn_prob_i >= min_risk

Expected incremental value of offer o for customer i:
    gain   = min(churn_prob_i, max(0, uplift_i) * effectiveness_o)
    value  = gain * clv_i
    cost   = monthly_charges_inr_i * discount_pct_o / 100 * duration_months_o + fixed_cost_inr_o

Writes the baseline scenario solution to server/data/baseline_optimization.json.
The live dashboard optimiser (server/src/optimizer.js) solves the same formulation
for interactive budget / offer edits.

Run: python3 ml/optimizer_pulp.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "server" / "data"

DEFAULT_BUDGET_INR = 5_000_000
MIN_UPLIFT = 0.02
MIN_RISK = 0.10
ELIGIBLE_FRACTION = 1.0  # consider all customers, rank by ROI


def offer_cost(offer: dict, monthly_charges: float) -> float:
    return monthly_charges * offer["discount_pct"] / 100.0 * offer["duration_months"] + offer["fixed_cost_inr"]


def expected_value(cust: dict, offer: dict) -> float:
    gain = min(cust["churn_prob"], max(0.0, cust["uplift"]) * offer["effectiveness"])
    return gain * cust["clv_inr"]


def solve(budget: float, offers: list[dict], customers: list[dict], min_uplift: float = MIN_UPLIFT,
          min_risk: float = MIN_RISK) -> dict:
    try:
        import pulp
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PuLP is required: pip install pulp") from exc

    prob = pulp.LpProblem("churnshield_offer_assignment", pulp.LpMaximize)
    x = {}
    for ci, c in enumerate(customers):
        if c["uplift"] < min_uplift or c["churn_prob"] < min_risk:
            continue
        for oi, o in enumerate(offers):
            cost = offer_cost(o, c["monthly_charges_inr"])
            value = expected_value(c, o)
            net = value - cost
            if cost <= 0 or net <= 0:
                continue
            x[(ci, oi)] = pulp.LpVariable(f"x_{ci}_{oi}", cat="Binary")

    prob += pulp.lpSum(
        (expected_value(customers[ci], offers[oi]) - offer_cost(offers[oi], customers[ci]["monthly_charges_inr"])) * var
        for (ci, oi), var in x.items()
    )
    prob += pulp.lpSum(
        offer_cost(offers[oi], customers[ci]["monthly_charges_inr"]) * var for (ci, oi), var in x.items()
    ) <= budget
    by_customer: dict[int, list] = {}
    for (ci, oi), var in x.items():
        by_customer.setdefault(ci, []).append(var)
    for ci, vars_ in by_customer.items():
        prob += pulp.lpSum(vars_) <= 1

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[prob.status]
    assignments = []
    spend = value = 0.0
    by_offer: dict[str, int] = {}
    for (ci, oi), var in x.items():
        if var.value() and var.value() > 0.5:
            c, o = customers[ci], offers[oi]
            cost = offer_cost(o, c["monthly_charges_inr"])
            val = expected_value(c, o)
            spend += cost
            value += val
            by_offer[o["id"]] = by_offer.get(o["id"], 0) + 1
            assignments.append({
                "customer_id": c["customer_id"], "offer_id": o["id"],
                "cost_inr": round(cost, 2), "expected_value_inr": round(val, 2),
                "net_inr": round(val - cost, 2),
            })
    return {
        "solver": f"PuLP CBC MILP ({status})",
        "variables": len(x),
        "constraints": len(by_customer) + 1,
        "budget_inr": budget,
        "constraints_input": {"min_uplift": min_uplift, "min_risk": min_risk},
        "selected_customers": len(assignments),
        "spend_inr": round(spend, 2),
        "expected_incremental_value_inr": round(value, 2),
        "expected_net_value_inr": round(value - spend, 2),
        "roi": round((value - spend) / spend, 4) if spend else 0.0,
        "by_offer": by_offer,
        "assignments": sorted(assignments, key=lambda a: -a["net_inr"]),
    }


def main() -> None:
    customers = json.loads((DATA / "customers.json").read_text())
    offers = json.loads((DATA / "offers.json").read_text())["offers"]
    result = solve(DEFAULT_BUDGET_INR, offers, customers)
    result["assignments"] = result["assignments"][:50]
    result["defaults"] = {"budget_inr": DEFAULT_BUDGET_INR, "min_uplift": MIN_UPLIFT, "min_risk": MIN_RISK}
    (DATA / "baseline_optimization.json").write_text(json.dumps(result, indent=2))
    print(f"PuLP {result['solver']}: selected={result['selected_customers']} spend=INR {result['spend_inr']:,.0f} "
          f"net=INR {result['expected_net_value_inr']:,.0f} ROI={result['roi']:.2%} by_offer={result['by_offer']}")


if __name__ == "__main__":
    main()
