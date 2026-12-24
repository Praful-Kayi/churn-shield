/**
 * ChurnShield offer optimizer (budget-constrained retention assignment).
 *
 * Mirrors the PuLP MILP in ml/optimizer_pulp.py for interactive budget / offer edits:
 *   maximise   sum_i sum_o x[i,o] * (expected_value[i,o] - cost[i,o])
 *   s.t.       sum_i sum_o cost[i,o] * x[i,o] <= budget
 *              sum_o x[i,o] <= 1   (at most one offer per customer)
 *              x[i,o] in {0,1}
 *
 * Solved with an ROI-ratio greedy knapsack (one offer per customer) followed by
 * local improvement: in-place offer upgrades, insertions into leftover budget and
 * 1-for-1 swaps. All monetary values are INR.
 */

export const OFFER_TYPES = ['discount', 'upgrade', 'bundle', 'service'];

const EPS = 1e-9;

export function offerCost(offer, customer) {
  const discount = Math.max(0, Number(offer.discount_pct) || 0);
  const duration = Math.max(0, Number(offer.duration_months) || 0);
  const fixed = Math.max(0, Number(offer.fixed_cost_inr) || 0);
  return customer.monthly_charges_inr * (discount / 100) * duration + fixed;
}

export function evaluateOffer(offer, customer) {
  const cost = offerCost(offer, customer);
  const effectiveness = Number(offer.effectiveness) || 0;
  // gain probability is capped by churn risk and by the modelled persuadable share
  const gainProb = Math.min(customer.churn_prob, Math.max(0, customer.uplift) * effectiveness);
  const value = gainProb * customer.clv_inr;
  return {
    cost_inr: cost,
    expected_value_inr: value,
    net_inr: value - cost,
    gain_prob: gainProb,
  };
}

function sumSpend(selected) {
  let s = 0;
  for (const cand of selected.values()) s += cand.cost_inr;
  return s;
}

function greedyFill(candidates, budget) {
  const selected = new Map();
  let spend = 0;
  for (const cand of candidates) {
    if (selected.has(cand.customer_id)) continue;
    if (spend + cand.cost_inr <= budget + EPS) {
      selected.set(cand.customer_id, cand);
      spend += cand.cost_inr;
    }
  }
  return selected;
}

export function solveOptimization({
  customers,
  offers,
  budgetInr,
  minUplift = 0.02,
  minRisk = 0.1,
  includeFrontier = true,
  topN = 100,
}) {
  const budget = Math.max(0, Number(budgetInr) || 0);
  const eligible = customers.filter(
    (c) => c.churn_prob >= minRisk && c.uplift >= minUplift && c.uplift > 0,
  );

  // Candidate assignment pairs (customer x offer) with positive net value.
  const candidates = [];
  const optionsByCustomer = new Map();
  for (const c of eligible) {
    for (const o of offers) {
      const ev = evaluateOffer(o, c);
      if (ev.expected_value_inr <= 0 || ev.net_inr <= 0) continue;
      if (ev.cost_inr > budget + EPS) continue; // can never fit in the campaign budget
      const ratio = ev.cost_inr > 0 ? ev.net_inr / ev.cost_inr : Number.MAX_SAFE_INTEGER;
      const cand = {
        customer_id: c.customer_id,
        c,
        offer: o,
        offer_id: o.id,
        offer_name: o.name,
        offer_type: o.type,
        cost_inr: ev.cost_inr,
        expected_value_inr: ev.expected_value_inr,
        net_inr: ev.net_inr,
        gain_prob: ev.gain_prob,
        ratio,
      };
      candidates.push(cand);
      if (!optionsByCustomer.has(c.customer_id)) optionsByCustomer.set(c.customer_id, []);
      optionsByCustomer.get(c.customer_id).push(cand);
    }
  }
  for (const opts of optionsByCustomer.values()) opts.sort((a, b) => b.net_inr - a.net_inr);

  candidates.sort(
    (a, b) =>
      b.ratio - a.ratio ||
      b.net_inr - a.net_inr ||
      a.cost_inr - b.cost_inr ||
      a.customer_id.localeCompare(b.customer_id),
  );

  // ---- initial greedy selection -------------------------------------------
  const selected = greedyFill(candidates, budget);

  // ---- local improvement passes ------------------------------------------
  for (let pass = 0; pass < 6; pass += 1) {
    let changed = false;
    let spend = sumSpend(selected);

    // (1) switch a selected customer to a higher-net offer that still fits.
    for (const [cid, cur] of [...selected]) {
      const opts = optionsByCustomer.get(cid) || [];
      let best = cur;
      for (const alt of opts) {
        if (alt === cur || alt.net_inr <= best.net_inr + 0.01) continue;
        if (spend - cur.cost_inr + alt.cost_inr <= budget + EPS) best = alt;
      }
      if (best !== cur) {
        selected.set(cid, best);
        spend = spend - cur.cost_inr + best.cost_inr;
        changed = true;
      }
    }

    // (2) insert the highest-net unselected customers that fit leftover budget.
    let inserted = true;
    let guard = 0;
    while (inserted && guard < 40) {
      inserted = false;
      guard += 1;
      const unselected = candidates
        .filter((cand) => !selected.has(cand.customer_id))
        .sort((a, b) => b.net_inr - a.net_inr);
      for (const cand of unselected) {
        if (spend + cand.cost_inr <= budget + EPS) {
          selected.set(cand.customer_id, cand);
          spend += cand.cost_inr;
          inserted = true;
          changed = true;
          break;
        }
      }
    }

    // (3) 1-for-1 swaps: replace low-net selections with high-net unselected ones.
    const bestUnselected = new Map();
    for (const cand of candidates) {
      if (selected.has(cand.customer_id)) continue;
      const prev = bestUnselected.get(cand.customer_id);
      if (!prev || cand.net_inr > prev.net_inr) bestUnselected.set(cand.customer_id, cand);
    }
    const uList = [...bestUnselected.values()].sort((a, b) => b.net_inr - a.net_inr);
    const sList = [...selected.values()].sort((a, b) => a.net_inr - b.net_inr);
    let swaps = 0;
    for (const s of sList) {
      if (swaps >= 40) break;
      const target = uList.find(
        (u) =>
          !selected.has(u.customer_id) &&
          u.net_inr > s.net_inr + 0.01 &&
          spend - s.cost_inr + u.cost_inr <= budget + EPS,
      );
      if (target) {
        selected.delete(s.customer_id);
        selected.set(target.customer_id, target);
        spend = spend - s.cost_inr + target.cost_inr;
        swaps += 1;
        changed = true;
      }
    }

    if (!changed) break;
  }

  // ---- aggregate results --------------------------------------------------
  let spend = 0;
  let value = 0;
  let net = 0;
  const byOfferMap = new Map();
  const bySegmentMap = new Map();
  const assignments = [];

  for (const cand of selected.values()) {
    spend += cand.cost_inr;
    value += cand.expected_value_inr;
    net += cand.net_inr;

    if (!byOfferMap.has(cand.offer_id)) {
      byOfferMap.set(cand.offer_id, {
        offer_id: cand.offer_id,
        offer_name: cand.offer_name,
        offer_type: cand.offer_type,
        customers: 0,
        spend_inr: 0,
        value_inr: 0,
        net_inr: 0,
      });
    }
    const bo = byOfferMap.get(cand.offer_id);
    bo.customers += 1;
    bo.spend_inr += cand.cost_inr;
    bo.value_inr += cand.expected_value_inr;
    bo.net_inr += cand.net_inr;

    const seg = cand.c.segment;
    if (!bySegmentMap.has(seg)) {
      bySegmentMap.set(seg, { segment: seg, customers: 0, spend_inr: 0, net_inr: 0 });
    }
    const bs = bySegmentMap.get(seg);
    bs.customers += 1;
    bs.spend_inr += cand.cost_inr;
    bs.net_inr += cand.net_inr;

    assignments.push({
      customer_id: cand.customer_id,
      offer_id: cand.offer_id,
      offer_name: cand.offer_name,
      offer_type: cand.offer_type,
      cost_inr: round2(cand.cost_inr),
      expected_value_inr: round2(cand.expected_value_inr),
      net_inr: round2(cand.net_inr),
      roi: cand.cost_inr > 0 ? round2(cand.net_inr / cand.cost_inr) : null,
      churn_prob: cand.c.churn_prob,
      uplift: cand.c.uplift,
      segment: cand.c.segment,
      risk_band: cand.c.risk_band,
      contract: cand.c.contract,
      tenure: cand.c.tenure,
      monthly_charges_inr: cand.c.monthly_charges_inr,
      clv_inr: cand.c.clv_inr,
    });
  }

  assignments.sort((a, b) => b.net_inr - a.net_inr || a.customer_id.localeCompare(b.customer_id));

  const byOffer = [...byOfferMap.values()]
    .map((o) => ({
      ...o,
      spend_inr: Math.round(o.spend_inr),
      value_inr: Math.round(o.value_inr),
      net_inr: Math.round(o.net_inr),
      share_pct: spend > 0 ? round2((o.spend_inr / spend) * 100) : 0,
    }))
    .sort((a, b) => b.net_inr - a.net_inr);

  const bySegment = [...bySegmentMap.values()]
    .map((s) => ({
      ...s,
      spend_inr: Math.round(s.spend_inr),
      net_inr: Math.round(s.net_inr),
    }))
    .sort((a, b) => b.net_inr - a.net_inr);

  // Budget sensitivity frontier (greedy re-solve at scaled budgets, fast).
  let frontier = [];
  if (includeFrontier && budget > 0) {
    frontier = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2].map((f) => {
      const b = budget * f;
      const sel = greedyFill(candidates, b);
      let sp = 0;
      let nt = 0;
      for (const cand of sel.values()) {
        sp += cand.cost_inr;
        nt += cand.net_inr;
      }
      return {
        budget_inr: Math.round(b),
        spend_inr: Math.round(sp),
        net_inr: Math.round(nt),
        roi: sp > 0 ? round2(nt / sp) : 0,
        selected_customers: sel.size,
        is_current: f === 1,
      };
    });
  }

  return {
    solver: 'ROI-ratio greedy knapsack + local search (mirrors the PuLP MILP)',
    currency: 'INR',
    budget_inr: Math.round(budget),
    constraints: { min_uplift: minUplift, min_risk: minRisk, max_offers_per_customer: 1 },
    eligible_customers: eligible.length,
    candidate_pairs: candidates.length,
    selected_customers: selected.size,
    spend_inr: round2(spend),
    expected_incremental_value_inr: round2(value),
    expected_net_value_inr: round2(net),
    roi: spend > 0 ? round2(net / spend) : 0,
    avg_cost_per_customer_inr: selected.size > 0 ? round2(spend / selected.size) : 0,
    budget_utilization_pct: budget > 0 ? round2((spend / budget) * 100) : 0,
    by_offer: byOffer,
    by_segment: bySegment,
    assignments: assignments.slice(0, topN),
    assignments_shown: Math.min(topN, assignments.length),
    frontier,
  };
}

function round2(x) {
  return Math.round((Number(x) || 0) * 100) / 100;
}
