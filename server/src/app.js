/**
 * ChurnShield API + static dashboard server (Express 5).
 *
 * Routes
 *   GET  /api/health
 *   GET  /api/overview                      portfolio + model metrics
 *   GET  /api/customers                     advanced filters (contract, tenure, risk, segment, ...)
 *   GET  /api/offers                        retention offer catalog
 *   POST /api/offers                        add offer
 *   PUT  /api/offers/:id                    edit offer
 *   DELETE /api/offers/:id                  remove offer
 *   POST /api/optimizer/solve               budget-constrained assignment under current offers
 *   GET  /api/optimizer/baseline            PuLP MILP reference scenario
 *   GET  /api/campaigns                     A/B campaign history
 *   POST /api/campaigns                     run + store a new A/B campaign
 *   GET  /api/campaigns/:id
 *   DELETE /api/campaigns/:id
 *   GET  /api/campaigns/:id/export?format=csv|pdf
 */
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { loadState, saveOffers, saveCampaigns, CLIENT_DIST } from './store.js';
import { solveOptimization, OFFER_TYPES } from './optimizer.js';
import { simulateCampaign, CAMPAIGN_CONFIG } from './simulate.js';
import { campaignCsv, streamCampaignPdf } from './report.js';

const SEGMENTS = ['persuadable', 'sure_thing', 'lost_cause', 'sleeping_dog'];
const RISK_BANDS = ['low', 'medium', 'high', 'critical'];
const CONTRACTS = ['Month-to-month', 'One year', 'Two year'];
const SORTS = ['churn_prob', 'uplift', 'clv_inr', 'tenure', 'monthly_charges_inr', 'customer_id', 'historical_treated', 'complaints', 'support_tickets'];
const SEGMENT_LABELS = {
  persuadable: 'Persuadables', sure_thing: 'Sure Things', lost_cause: 'Lost Causes', sleeping_dog: 'Sleeping Dogs',
};

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function parseList(value) {
  if (value === undefined || value === null || value === '') return null;
  const list = String(value).split(',').map((s) => s.trim()).filter(Boolean);
  return list.length ? list : null;
}

function optNumber(value, name, { min = -Infinity, max = Infinity, integer = false } = {}) {
  if (value === undefined || value === null || value === '') return null;
  const n = Number(value);
  if (!Number.isFinite(n)) throw new HttpError(400, `${name} must be a finite number`);
  if (integer && !Number.isInteger(n)) throw new HttpError(400, `${name} must be an integer`);
  if (n < min || n > max) throw new HttpError(400, `${name} must be between ${min} and ${max}`);
  return n;
}

function reqNumber(value, name, opts) {
  const n = optNumber(value, name, opts);
  if (n === null) throw new HttpError(400, `${name} is required`);
  return n;
}

function round(x, digits = 2) {
  const f = 10 ** digits;
  return Math.round((Number(x) || 0) * f) / f;
}

function buildPortfolio(customers) {
  let monthly = 0;
  let valueAtRisk = 0;
  let savable = 0;
  const segMap = new Map();
  const bandMap = new Map();
  const contractMap = new Map();
  const buckets = [
    { label: '0-6 mo', min: 0, max: 6 }, { label: '7-12 mo', min: 7, max: 12 },
    { label: '13-24 mo', min: 13, max: 24 }, { label: '25-36 mo', min: 25, max: 36 },
    { label: '37-48 mo', min: 37, max: 48 }, { label: '49+ mo', min: 49, max: 9999 },
  ].map((b) => ({ ...b, customers: 0, churn_sum: 0 }));

  for (const c of customers) {
    monthly += c.monthly_charges_inr;
    valueAtRisk += c.churn_prob * c.clv_inr;
    savable += Math.min(c.churn_prob, Math.max(0, c.uplift)) * c.clv_inr;

    if (!segMap.has(c.segment)) {
      segMap.set(c.segment, { segment: c.segment, label: SEGMENT_LABELS[c.segment] || c.segment, customers: 0, churn_sum: 0, uplift_sum: 0, clv_sum: 0, value_at_risk_inr: 0, savable_value_inr: 0 });
    }
    const s = segMap.get(c.segment);
    s.customers += 1;
    s.churn_sum += c.churn_prob;
    s.uplift_sum += c.uplift;
    s.clv_sum += c.clv_inr;
    s.value_at_risk_inr += c.churn_prob * c.clv_inr;
    s.savable_value_inr += Math.min(c.churn_prob, Math.max(0, c.uplift)) * c.clv_inr;

    if (!bandMap.has(c.risk_band)) bandMap.set(c.risk_band, { band: c.risk_band, customers: 0, churn_sum: 0 });
    const b = bandMap.get(c.risk_band);
    b.customers += 1;
    b.churn_sum += c.churn_prob;

    if (!contractMap.has(c.contract)) contractMap.set(c.contract, { contract: c.contract, customers: 0, churn_sum: 0, revenue_sum: 0 });
    const k = contractMap.get(c.contract);
    k.customers += 1;
    k.churn_sum += c.churn_prob;
    k.revenue_sum += c.monthly_charges_inr;

    const bucket = buckets.find((bk) => c.tenure >= bk.min && c.tenure <= bk.max);
    if (bucket) { bucket.customers += 1; bucket.churn_sum += c.churn_prob; }
  }

  const segments = [...segMap.values()].map((s) => ({
    ...s,
    churn_sum: undefined,
    uplift_sum: undefined,
    clv_sum: undefined,
    avg_churn_prob: round(s.churn_sum / s.customers, 4),
    avg_uplift: round(s.uplift_sum / s.customers, 4),
    avg_clv_inr: Math.round(s.clv_sum / s.customers),
    total_clv_inr: Math.round(s.clv_sum),
    value_at_risk_inr: Math.round(s.value_at_risk_inr),
    savable_value_inr: Math.round(s.savable_value_inr),
  })).map(({ churn_sum, uplift_sum, clv_sum, ...rest }) => rest);

  const segOrder = ['persuadable', 'sure_thing', 'lost_cause', 'sleeping_dog'];
  segments.sort((a, b) => segOrder.indexOf(a.segment) - segOrder.indexOf(b.segment));

  const riskBands = ['low', 'medium', 'high', 'critical']
    .filter((band) => bandMap.has(band))
    .map((band) => {
      const b = bandMap.get(band);
      return { band: band, customers: b.customers, avg_churn_prob: round(b.churn_sum / b.customers, 4) };
    });

  const contractDistribution = [...contractMap.values()].map((k) => ({
    contract: k.contract,
    customers: k.customers,
    avg_churn_prob: round(k.churn_sum / k.customers, 4),
    monthly_revenue_inr: Math.round(k.revenue_sum),
  })).sort((a, b) => CONTRACTS.indexOf(a.contract) - CONTRACTS.indexOf(b.contract));

  const tenureBuckets = buckets.map((b) => ({
    label: b.label,
    customers: b.customers,
    churn_rate: b.customers ? round(b.churn_sum / b.customers, 4) : 0,
  }));

  return {
    customers: customers.length,
    monthly_revenue_inr: Math.round(monthly),
    value_at_risk_inr: Math.round(valueAtRisk),
    savable_value_inr: Math.round(savable),
    avg_churn_prob: round(customers.reduce((s, c) => s + c.churn_prob, 0) / customers.length, 4),
    avg_uplift: round(customers.reduce((s, c) => s + c.uplift, 0) / customers.length, 4),
    segments,
    risk_bands: riskBands,
    contract_distribution: contractDistribution,
    tenure_buckets: tenureBuckets,
  };
}

function validateOfferPayload(body) {
  if (!body || typeof body !== 'object') throw new HttpError(400, 'Request body must be a JSON object');
  const errors = [];
  const name = typeof body.name === 'string' ? body.name.trim() : '';
  if (name.length < 2 || name.length > 80) errors.push('name must be 2-80 characters');
  const type = body.type ?? 'discount';
  if (!OFFER_TYPES.includes(type)) errors.push(`type must be one of: ${OFFER_TYPES.join(', ')}`);
  const check = (field, label, min, max, integer = false) => {
    const raw = body[field];
    if (raw === undefined || raw === null || raw === '') { errors.push(`${field} is required`); return 0; }
    const n = Number(raw);
    if (!Number.isFinite(n)) { errors.push(`${field} must be a number`); return 0; }
    if (integer && !Number.isInteger(n)) { errors.push(`${field} must be an integer`); return 0; }
    if (n < min || n > max) { errors.push(`${field} must be between ${min} and ${max}`); return 0; }
    return n;
  };
  const discount_pct = check('discount_pct', 'discount_pct', 0, 60);
  const duration_months = check('duration_months', 'duration_months', 1, 24, true);
  const fixed_cost_inr = check('fixed_cost_inr', 'fixed_cost_inr', 0, 50000);
  const effectiveness = check('effectiveness', 'effectiveness', 0.1, 3);
  if (discount_pct === 0 && fixed_cost_inr === 0) errors.push('an offer needs either a discount or a fixed cost (cost cannot be zero)');
  const description = typeof body.description === 'string' ? body.description.trim().slice(0, 240) : '';
  if (errors.length) throw new HttpError(400, errors.join('; '));
  return { name, type, discount_pct, duration_months, fixed_cost_inr, effectiveness, description };
}

function slugifyOfferId(name) {
  const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 24) || 'offer';
  return `ofr_${slug}`;
}

function snapshotOffer(o) {
  return {
    id: o.id, name: o.name, type: o.type, discount_pct: o.discount_pct,
    duration_months: o.duration_months, fixed_cost_inr: o.fixed_cost_inr,
    effectiveness: o.effectiveness,
  };
}

function makeCampaign(state, { name, offer, target, splitRatio, seed, createdAt }) {
  const results = simulateCampaign({
    customers: state.customers, offer, target, splitRatio, seed,
  });
  return {
    id: `cmp_${crypto.randomUUID().replace(/-/g, '').slice(0, 10)}`,
    name,
    status: 'completed',
    created_at: createdAt || new Date().toISOString(),
    offer: snapshotOffer(offer),
    target: {
      segment: target.segment || 'all',
      min_risk: target.min_risk ?? 0,
      min_uplift: target.min_uplift ?? 0,
      contract: target.contract || 'all',
      max_customers: target.max_customers ?? null,
    },
    split_ratio: results.split_ratio,
    seed: results.seed,
    config: { ...CAMPAIGN_CONFIG, currency: 'INR' },
    results,
  };
}

function seedDefaultCampaigns(state) {
  if (!state.seedCampaignsRequested) return;
  const now = Date.now();
  const specs = [
    { name: 'Q3 Win-Back Discount 20% (Persuadables)', offerId: 'ofr_discount_20', target: { segment: 'persuadable', min_risk: 0.35, min_uplift: 0.02, contract: 'all', max_customers: 1500 }, splitRatio: 0.5, seed: 7, daysAgo: 21 },
    { name: 'Loyalty Discount 10% (At-Risk Base)', offerId: 'ofr_discount_10', target: { segment: 'all', min_risk: 0.25, min_uplift: 0, contract: 'all', max_customers: 1400 }, splitRatio: 0.5, seed: 11, daysAgo: 14 },
    { name: 'Contract Upgrade Pilot (Month-to-Month)', offerId: 'ofr_contract_upgrade', target: { segment: 'persuadable', min_risk: 0.5, min_uplift: 0.03, contract: 'Month-to-month', max_customers: 900 }, splitRatio: 0.5, seed: 23, daysAgo: 5 },
    { name: 'Free Data Boost for Bill-Shock Customers', offerId: 'ofr_data_boost', target: { segment: 'persuadable', min_risk: 0.3, min_uplift: 0.04, contract: 'all', max_customers: 1000 }, splitRatio: 0.5, seed: 31, daysAgo: 2 },
  ];
  for (const spec of specs) {
    const offer = state.offers.find((o) => o.id === spec.offerId);
    if (!offer) continue;
    state.campaigns.push(makeCampaign(state, {
      name: spec.name, offer, target: spec.target, splitRatio: spec.splitRatio, seed: spec.seed,
      createdAt: new Date(now - spec.daysAgo * 86400000).toISOString(),
    }));
  }
  saveCampaigns(state.campaigns);
}

export function createApp() {
  const state = loadState();
  seedDefaultCampaigns(state);
  const portfolio = buildPortfolio(state.customers);

  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '100kb' }));

  // Basic hardening headers
  app.use((req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'SAMEORIGIN');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader(
      'Content-Security-Policy',
      "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'self'",
    );
    next();
  });

  // Reject cross-origin state changes (same-origin dashboard only)
  app.use('/api', (req, res, next) => {
    if (!['POST', 'PUT', 'PATCH', 'DELETE'].includes(req.method)) return next();
    const origin = req.get('origin');
    if (!origin) return next();
    try {
      if (new URL(origin).host !== req.get('host')) {
        return res.status(403).json({ error: 'Cross-origin request rejected' });
      }
    } catch {
      return res.status(403).json({ error: 'Invalid Origin header' });
    }
    return next();
  });

  // ------------------------------------------------------------------ health
  app.get('/api/health', (req, res) => {
    res.json({
      status: 'ok', service: 'churnshield', currency: 'INR',
      customers: state.customers.length, offers: state.offers.length, campaigns: state.campaigns.length,
    });
  });

  // ---------------------------------------------------------------- overview
  app.get('/api/overview', (req, res) => {
    res.json({
      generated_at: state.metrics.generated_at,
      currency: 'INR',
      dataset: state.metrics.dataset,
      churn: state.metrics.churn,
      uplift: state.metrics.uplift,
      portfolio,
      experiment_config: { ...CAMPAIGN_CONFIG, currency: 'INR' },
      offers: state.offers.map(snapshotOffer),
    });
  });

  // --------------------------------------------------------------- customers
  app.get('/api/customers', (req, res) => {
    const q = req.query;
    const contracts = parseList(q.contract);
    const segments = parseList(q.segment);
    const bands = parseList(q.risk_band);
    if (contracts) {
      const bad = contracts.filter((c) => !CONTRACTS.includes(c));
      if (bad.length) throw new HttpError(400, `Unknown contract filter: ${bad.join(', ')}`);
    }
    if (segments) {
      const bad = segments.filter((s) => !SEGMENTS.includes(s));
      if (bad.length) throw new HttpError(400, `Unknown segment filter: ${bad.join(', ')}`);
    }
    if (bands) {
      const bad = bands.filter((b) => !RISK_BANDS.includes(b));
      if (bad.length) throw new HttpError(400, `Unknown risk_band filter: ${bad.join(', ')}`);
    }

    const tenureMin = optNumber(q.tenure_min, 'tenure_min', { min: 0, max: 120 });
    const tenureMax = optNumber(q.tenure_max, 'tenure_max', { min: 0, max: 120 });
    if (tenureMin !== null && tenureMax !== null && tenureMin > tenureMax) {
      throw new HttpError(400, 'tenure_min cannot be greater than tenure_max');
    }
    const riskMin = optNumber(q.risk_min, 'risk_min', { min: 0, max: 1 });
    const riskMax = optNumber(q.risk_max, 'risk_max', { min: 0, max: 1 });
    if (riskMin !== null && riskMax !== null && riskMin > riskMax) {
      throw new HttpError(400, 'risk_min cannot be greater than risk_max');
    }
    const upliftMin = optNumber(q.uplift_min, 'uplift_min', { min: -1, max: 1 });
    const monthlyMin = optNumber(q.monthly_min, 'monthly_min', { min: 0, max: 100000 });
    const monthlyMax = optNumber(q.monthly_max, 'monthly_max', { min: 0, max: 100000 });
    if (monthlyMin !== null && monthlyMax !== null && monthlyMin > monthlyMax) {
      throw new HttpError(400, 'monthly_min cannot be greater than monthly_max');
    }
    const search = typeof q.search === 'string' ? q.search.trim().toLowerCase() : '';
    if (search.length > 40) throw new HttpError(400, 'search term is too long');

    const sort = q.sort ? String(q.sort) : 'churn_prob';
    if (!SORTS.includes(sort)) throw new HttpError(400, `sort must be one of: ${SORTS.join(', ')}`);
    const order = q.order === 'asc' ? 'asc' : 'desc';
    const pageSize = optNumber(q.page_size, 'page_size', { min: 1, max: 200, integer: true }) ?? 25;
    const page = optNumber(q.page, 'page', { min: 1, max: 10000, integer: true }) ?? 1;

    let rows = state.customers;
    if (contracts) rows = rows.filter((c) => contracts.includes(c.contract));
    if (segments) rows = rows.filter((c) => segments.includes(c.segment));
    if (bands) rows = rows.filter((c) => bands.includes(c.risk_band));
    if (tenureMin !== null) rows = rows.filter((c) => c.tenure >= tenureMin);
    if (tenureMax !== null) rows = rows.filter((c) => c.tenure <= tenureMax);
    if (riskMin !== null) rows = rows.filter((c) => c.churn_prob >= riskMin);
    if (riskMax !== null) rows = rows.filter((c) => c.churn_prob <= riskMax);
    if (upliftMin !== null) rows = rows.filter((c) => c.uplift >= upliftMin);
    if (monthlyMin !== null) rows = rows.filter((c) => c.monthly_charges_inr >= monthlyMin);
    if (monthlyMax !== null) rows = rows.filter((c) => c.monthly_charges_inr <= monthlyMax);
    if (search) rows = rows.filter((c) => c.customer_id.toLowerCase().includes(search));

    const dir = order === 'asc' ? 1 : -1;
    rows = [...rows].sort((a, b) => {
      const av = a[sort];
      const bv = b[sort];
      if (typeof av === 'string' || typeof bv === 'string') {
        return dir * String(av).localeCompare(String(bv)) || a.customer_id.localeCompare(b.customer_id);
      }
      return dir * (av - bv) || a.customer_id.localeCompare(b.customer_id);
    });

    const filtered = rows.length;
    const pages = Math.max(1, Math.ceil(filtered / pageSize));
    const safePage = Math.min(page, pages);
    const start = (safePage - 1) * pageSize;
    const pageRows = rows.slice(start, start + pageSize);

    // Summary of the filtered slice (not just the page)
    let churnSum = 0;
    let upliftSum = 0;
    let revenue = 0;
    let riskValue = 0;
    const segCounts = {};
    for (const c of rows) {
      churnSum += c.churn_prob;
      upliftSum += c.uplift;
      revenue += c.monthly_charges_inr;
      riskValue += c.churn_prob * c.clv_inr;
      segCounts[c.segment] = (segCounts[c.segment] || 0) + 1;
    }

    res.json({
      currency: 'INR',
      total: state.customers.length,
      filtered,
      page: safePage,
      page_size: pageSize,
      pages,
      customers: pageRows,
      summary: {
        customers: filtered,
        avg_churn_prob: filtered ? round(churnSum / filtered, 4) : 0,
        avg_uplift: filtered ? round(upliftSum / filtered, 4) : 0,
        monthly_revenue_inr: Math.round(revenue),
        value_at_risk_inr: Math.round(riskValue),
        segments: segCounts,
      },
      filter_options: {
        contracts: CONTRACTS, segments: SEGMENTS, risk_bands: RISK_BANDS,
        tenure_range: [0, 72],
      },
    });
  });

  // ------------------------------------------------------------------ offers
  app.get('/api/offers', (req, res) => {
    res.json({ currency: 'INR', offers: state.offers });
  });

  app.post('/api/offers', (req, res) => {
    const clean = validateOfferPayload(req.body);
    const base = slugifyOfferId(clean.name);
    let id = base;
    let n = 2;
    while (state.offers.some((o) => o.id === id)) {
      id = `${base}_${n}`;
      n += 1;
    }
    const offer = { id, ...clean };
    state.offers.push(offer);
    saveOffers(state.offers);
    res.status(201).json({ currency: 'INR', offer, offers: state.offers });
  });

  app.put('/api/offers/:id', (req, res) => {
    const idx = state.offers.findIndex((o) => o.id === req.params.id);
    if (idx === -1) throw new HttpError(404, 'Offer not found');
    const clean = validateOfferPayload(req.body);
    const offer = { id: state.offers[idx].id, ...clean };
    state.offers[idx] = offer;
    saveOffers(state.offers);
    res.json({ currency: 'INR', offer, offers: state.offers });
  });

  app.delete('/api/offers/:id', (req, res) => {
    const idx = state.offers.findIndex((o) => o.id === req.params.id);
    if (idx === -1) throw new HttpError(404, 'Offer not found');
    if (state.offers.length <= 1) throw new HttpError(400, 'At least one retention offer is required');
    const [removed] = state.offers.splice(idx, 1);
    saveOffers(state.offers);
    res.json({ currency: 'INR', removed: removed.id, offers: state.offers });
  });

  // --------------------------------------------------------------- optimizer
  app.get('/api/optimizer/baseline', (req, res) => {
    if (!state.baseline) return res.status(404).json({ error: 'PuLP baseline not generated. Run python3 ml/optimizer_pulp.py' });
    return res.json({ currency: 'INR', baseline: state.baseline });
  });

  app.post('/api/optimizer/solve', (req, res) => {
    const body = req.body || {};
    const budget = reqNumber(body.budget_inr, 'budget_inr', { min: 0, max: 1e9 });
    const minUplift = optNumber(body.min_uplift, 'min_uplift', { min: 0, max: 1 }) ?? 0.02;
    const minRisk = optNumber(body.min_risk, 'min_risk', { min: 0, max: 1 }) ?? 0.1;
    if (!state.offers.length) throw new HttpError(400, 'Add at least one retention offer before optimizing');
    const result = solveOptimization({
      customers: state.customers,
      offers: state.offers,
      budgetInr: budget,
      minUplift,
      minRisk,
      includeFrontier: body.include_frontier !== false,
      topN: 100,
    });
    res.json({ ...result, offers: state.offers.map(snapshotOffer) });
  });

  // --------------------------------------------------------------- campaigns
  app.get('/api/campaigns', (req, res) => {
    const list = [...state.campaigns]
      .sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)))
      .map((c) => ({
        id: c.id, name: c.name, status: c.status, created_at: c.created_at,
        offer: c.offer, target: c.target, split_ratio: c.split_ratio, seed: c.seed,
        results: c.results,
      }));
    res.json({
      currency: 'INR',
      campaigns: list,
      experiment_config: { ...CAMPAIGN_CONFIG, currency: 'INR' },
      offers: state.offers,
      target_segments: ['all', ...SEGMENTS],
    });
  });

  app.post('/api/campaigns', (req, res) => {
    const body = req.body || {};
    const name = typeof body.name === 'string' ? body.name.trim() : '';
    if (name.length < 2 || name.length > 90) throw new HttpError(400, 'name must be 2-90 characters');
    const offer = state.offers.find((o) => o.id === body.offer_id);
    if (!offer) throw new HttpError(400, 'A valid offer_id from the offer catalog is required');
    const t = body.target && typeof body.target === 'object' ? body.target : {};
    const segment = t.segment || 'all';
    if (segment !== 'all' && !SEGMENTS.includes(segment)) throw new HttpError(400, `target.segment must be one of: all, ${SEGMENTS.join(', ')}`);
    const contract = t.contract || 'all';
    if (contract !== 'all' && !CONTRACTS.includes(contract)) throw new HttpError(400, `target.contract must be one of: all, ${CONTRACTS.join(', ')}`);
    const minRisk = optNumber(t.min_risk, 'target.min_risk', { min: 0, max: 1 }) ?? 0;
    const minUplift = optNumber(t.min_uplift, 'target.min_uplift', { min: -1, max: 1 }) ?? 0;
    const maxCustomers = optNumber(t.max_customers, 'target.max_customers', { min: 50, max: state.customers.length, integer: true });
    const splitRatio = optNumber(body.split_ratio, 'split_ratio', { min: 0.1, max: 0.9 }) ?? 0.5;
    const seed = optNumber(body.seed, 'seed', { min: 1, max: 2147483647, integer: true }) ?? Math.floor(Math.random() * 900000) + 1000;

    const target = { segment, min_risk: minRisk, min_uplift: minUplift, contract, max_customers: maxCustomers };
    const campaign = makeCampaign(state, { name, offer, target, splitRatio, seed });
    if (!campaign.results.targeted_customers) {
      throw new HttpError(400, 'No customers match this target definition. Loosen the segment, risk or uplift thresholds.');
    }
    state.campaigns.push(campaign);
    saveCampaigns(state.campaigns);
    res.status(201).json({ currency: 'INR', campaign });
  });

  const findCampaign = (id) => {
    const c = state.campaigns.find((x) => x.id === id);
    if (!c) throw new HttpError(404, 'Campaign not found');
    return c;
  };

  app.get('/api/campaigns/:id/export', (req, res) => {
    const campaign = findCampaign(req.params.id);
    const format = String(req.query.format || 'csv').toLowerCase();
    if (format === 'csv') {
      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="churnshield-campaign-${campaign.id}.csv"`);
      return res.send(campaignCsv(campaign));
    }
    if (format === 'pdf') {
      return streamCampaignPdf(res, campaign);
    }
    throw new HttpError(400, 'format must be csv or pdf');
  });

  app.get('/api/campaigns/:id', (req, res) => {
    res.json({ currency: 'INR', campaign: findCampaign(req.params.id) });
  });

  app.delete('/api/campaigns/:id', (req, res) => {
    const idx = state.campaigns.findIndex((x) => x.id === req.params.id);
    if (idx === -1) throw new HttpError(404, 'Campaign not found');
    const [removed] = state.campaigns.splice(idx, 1);
    saveCampaigns(state.campaigns);
    res.json({ currency: 'INR', removed: removed.id, campaigns: state.campaigns.length });
  });

  // Unknown API routes
  app.use('/api', (req, res) => {
    res.status(404).json({ error: 'API endpoint not found' });
  });

  // Static dashboard (built React app)
  if (fs.existsSync(CLIENT_DIST)) {
    app.use(express.static(CLIENT_DIST, { index: false, maxAge: '1h' }));
    app.get(/^\/(?!api).*/, (req, res, next) => {
      if (req.method !== 'GET') return next();
      return res.sendFile(path.join(CLIENT_DIST, 'index.html'));
    });
  }

  // Central error handler
  // eslint-disable-next-line no-unused-vars
  app.use((err, req, res, next) => {
    if (res.headersSent) return next(err);
    const status = err.status || 500;
    if (status >= 500) console.error('[churnshield] error:', err);
    const message = status === 400 && err.type === 'entity.parse.failed'
      ? 'Invalid JSON body'
      : (err.message || 'Internal server error');
    return res.status(status).json({ error: status >= 500 ? 'Internal server error' : message });
  });

  return app;
}
