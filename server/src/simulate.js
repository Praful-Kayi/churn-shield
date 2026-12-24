/**
 * ChurnShield A/B campaign experimentation framework.
 *
 * Randomised controlled experiment over the scored customer panel:
 *   - target population filtered by segment / risk / uplift / contract (then capped)
 *   - customers randomised to treatment vs control (splitRatio)
 *   - retention outcomes simulated from the churn + uplift models:
 *         P(retain | control)   = 1 - churn_prob
 *         P(retain | treatment) = 1 - churn_prob + uplift * offer.effectiveness
 *   - incremental retained customers, incremental revenue (INR), incentive spend,
 *     two-proportion z-test, 95% confidence interval and ROI.
 *
 * Results are a Monte-Carlo simulation of the experiment on the holdout-scored panel,
 * not live billing data. All monetary values are in Indian Rupees (INR).
 */
import { offerCost } from './optimizer.js';

export const CAMPAIGN_CONFIG = {
  horizon_months: 12,
  margin: 0.65,
  confidence: 0.95,
};

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalCdf(x) {
  // Abramowitz & Stegun 7.1.26, |err| < 7.5e-8
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.2316419 * ax);
  const d = 0.3989422804 * Math.exp(-0.5 * ax * ax);
  let p = d * t * (0.31938153 + t * (-0.35656378 + t * (1.78147794 + t * (-1.82125598 + t * 1.33027443))));
  p = 1 - p;
  return x >= 0 ? p : 1 - p;
}

export function twoProportionZTest(xT, nT, xC, nC) {
  if (!nT || !nC) return { z: 0, p_value: 1 };
  const pT = xT / nT;
  const pC = xC / nC;
  const pooled = (xT + xC) / (nT + nC);
  const se = Math.sqrt(Math.max(pooled * (1 - pooled) * (1 / nT + 1 / nC), 1e-12));
  const z = (pT - pC) / se;
  const p = 2 * (1 - normalCdf(Math.abs(z)));
  return { z: round4(z), p_value: round6(Math.min(1, Math.max(0, p))) };
}

export function filterTarget(customers, target = {}) {
  const {
    segment = 'all', min_risk = 0, min_uplift = 0, contract = 'all', max_customers = null,
  } = target;
  let pool = customers.filter((c) => {
    if (segment && segment !== 'all' && c.segment !== segment) return false;
    if (c.churn_prob < min_risk) return false;
    if (c.uplift < min_uplift) return false;
    if (contract && contract !== 'all' && c.contract !== contract) return false;
    return true;
  });
  if (max_customers && pool.length > max_customers) {
    pool = [...pool]
      .sort(
        (a, b) =>
          b.uplift * b.clv_inr - a.uplift * a.clv_inr ||
          b.churn_prob - a.churn_prob ||
          a.customer_id.localeCompare(b.customer_id),
      )
      .slice(0, max_customers);
  }
  return pool;
}

export function simulateCampaign({
  customers, offer, target = {}, splitRatio = 0.5, seed = 42,
}) {
  const rng = mulberry32(Number(seed) || 1);
  const population = filterTarget(customers, target);
  const n = population.length;
  const ratio = Math.min(0.9, Math.max(0.1, Number(splitRatio) || 0.5));
  const effectiveness = Number(offer.effectiveness) || 0;

  const arms = {
    treatment: { n: 0, retained: 0, retained_value_inr: 0, incentive_inr: 0 },
    control: { n: 0, retained: 0, retained_value_inr: 0, incentive_inr: 0 },
  };

  for (const c of population) {
    const isTreated = rng() < ratio;
    const pControl = Math.min(1, Math.max(0, 1 - c.churn_prob));
    const pTreat = Math.min(1, Math.max(0, 1 - c.churn_prob + c.uplift * effectiveness));
    const pRetain = isTreated ? pTreat : pControl;
    const retained = rng() < pRetain ? 1 : 0;
    const arm = isTreated ? arms.treatment : arms.control;
    arm.n += 1;
    arm.retained += retained;
    if (retained) arm.retained_value_inr += c.clv_inr;
    if (isTreated) arm.incentive_inr += offerCost(offer, c);
  }

  const nT = arms.treatment.n;
  const nC = arms.control.n;
  const rateT = nT ? arms.treatment.retained / nT : 0;
  const rateC = nC ? arms.control.retained / nC : 0;
  const absoluteLift = rateT - rateC;
  const zTest = twoProportionZTest(arms.treatment.retained, nT, arms.control.retained, nC);

  const seLift = Math.sqrt(
    Math.max((rateT * (1 - rateT)) / Math.max(nT, 1) + (rateC * (1 - rateC)) / Math.max(nC, 1), 1e-12),
  );
  const z95 = 1.96;
  const ciLow = absoluteLift - z95 * seLift;
  const ciHigh = absoluteLift + z95 * seLift;

  const avgClv = n ? population.reduce((s, c) => s + c.clv_inr, 0) / n : 0;
  const incrementalRetained = absoluteLift * n; // if the whole target were treated
  const incrementalRevenue = nT && nC
    ? (arms.treatment.retained_value_inr / nT - arms.control.retained_value_inr / nC) * n
    : 0;

  const treatedShare = n ? nT / n : 0;
  const observedIncentive = arms.treatment.incentive_inr;
  const fullRolloutIncentive = treatedShare > 0 ? observedIncentive / treatedShare : 0;
  const netIncremental = incrementalRevenue - fullRolloutIncentive;
  const roi = fullRolloutIncentive > 0 ? netIncremental / fullRolloutIncentive : 0;

  // baseline "spray and pray" comparison: offers to everyone, including sure things
  const sprayRevenue = 0; // reference: not computed; keep scope tight

  const results = {
    targeted_customers: n,
    arms: {
      treatment: {
        n: nT,
        retained: arms.treatment.retained,
        retention_rate: round4(rateT),
        retained_value_inr: Math.round(arms.treatment.retained_value_inr),
        incentive_inr: Math.round(observedIncentive),
        avg_incentive_inr: nT ? Math.round(observedIncentive / nT) : 0,
      },
      control: {
        n: nC,
        retained: arms.control.retained,
        retention_rate: round4(rateC),
        retained_value_inr: Math.round(arms.control.retained_value_inr),
        incentive_inr: 0,
      },
    },
    split_ratio: ratio,
    seed: Number(seed) || 1,
    absolute_lift: round4(absoluteLift),
    absolute_lift_pp: round2(absoluteLift * 100),
    relative_lift: rateC > 0 ? round4(absoluteLift / rateC) : 0,
    relative_lift_pct: rateC > 0 ? round2((absoluteLift / rateC) * 100) : 0,
    incremental_retained_customers: round2(incrementalRetained),
    incremental_revenue_inr: Math.round(incrementalRevenue),
    incremental_retained_value_inr: Math.round(incrementalRevenue),
    incentive_spend_inr: Math.round(fullRolloutIncentive),
    observed_incentive_spend_inr: Math.round(observedIncentive),
    net_incremental_value_inr: Math.round(netIncremental),
    roi_pct: round2(roi * 100),
    cost_per_incremental_retained_inr:
      incrementalRetained > 0 ? Math.round(fullRolloutIncentive / incrementalRetained) : null,
    avg_clv_inr: Math.round(avgClv),
    z_score: zTest.z,
    p_value: zTest.p_value,
    confidence_level: CAMPAIGN_CONFIG.confidence,
    ci_lift_pct: [round2(ciLow * 100), round2(ciHigh * 100)],
    statistically_significant: zTest.p_value < 0.05,
    significance_label:
      zTest.p_value < 0.01 ? 'significant at 99% confidence'
        : zTest.p_value < 0.05 ? 'significant at 95% confidence'
          : 'not statistically significant at 95% confidence',
    horizon_months: CAMPAIGN_CONFIG.horizon_months,
    margin: CAMPAIGN_CONFIG.margin,
    currency: 'INR',
    note:
      'Simulated A/B experiment: outcomes are Monte-Carlo draws from the churn and uplift models on the scored panel; incentive spend is the full-rollout cost of the tested offer.',
  };

  return results;
}

function round2(x) { return Math.round((Number(x) || 0) * 100) / 100; }
function round4(x) { return Math.round((Number(x) || 0) * 10000) / 10000; }
function round6(x) { return Math.round((Number(x) || 0) * 1e6) / 1e6; }
