/**
 * Data store for ChurnShield: loads ML artifacts and persists mutable state
 * (offer catalog and campaign history) as atomic JSON files.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DATA_DIR = process.env.CHURNSHIELD_DATA_DIR || path.resolve(HERE, '..', 'data');
export const CLIENT_DIST =
  process.env.CHURNSHIELD_CLIENT_DIST || path.resolve(HERE, '..', '..', 'client', 'dist');

const OFFERS_FILE = () => path.join(DATA_DIR, 'offers.json');
const CAMPAIGNS_FILE = () => path.join(DATA_DIR, 'campaigns.json');

export const FALLBACK_OFFERS = [
  { id: 'ofr_discount_10', name: 'Loyalty Discount 10%', type: 'discount', discount_pct: 10, duration_months: 6, fixed_cost_inr: 150, effectiveness: 0.95, description: '10% off for 6 months.' },
  { id: 'ofr_discount_20', name: 'Win-Back Discount 20%', type: 'discount', discount_pct: 20, duration_months: 6, fixed_cost_inr: 250, effectiveness: 1.15, description: '20% off for 6 months.' },
  { id: 'ofr_data_boost', name: 'Free Data Boost', type: 'upgrade', discount_pct: 0, duration_months: 6, fixed_cost_inr: 420, effectiveness: 1.1, description: '15 GB/month extra data free.' },
  { id: 'ofr_contract_upgrade', name: 'Contract Upgrade + 15% Off', type: 'upgrade', discount_pct: 15, duration_months: 12, fixed_cost_inr: 900, effectiveness: 1.3, description: 'One-year plan with 15% off.' },
  { id: 'ofr_priority_support', name: 'Priority Care Bundle', type: 'bundle', discount_pct: 5, duration_months: 3, fixed_cost_inr: 320, effectiveness: 1.05, description: 'Priority support queue.' },
  { id: 'ofr_device_credit', name: 'Device Upgrade Credit', type: 'upgrade', discount_pct: 0, duration_months: 12, fixed_cost_inr: 1400, effectiveness: 1.25, description: 'Device upgrade credit on renewal.' },
];

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function writeJsonAtomic(file, data) {
  const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2));
  fs.renameSync(tmp, file);
}

export function loadState() {
  for (const name of ['customers.json', 'metrics.json']) {
    const p = path.join(DATA_DIR, name);
    if (!fs.existsSync(p)) {
      throw new Error(`Missing ML artifact ${p}. Run: python3 ml/build_artifacts.py`);
    }
  }
  const customers = readJson(path.join(DATA_DIR, 'customers.json'));
  const metrics = readJson(path.join(DATA_DIR, 'metrics.json'));

  const baselinePath = path.join(DATA_DIR, 'baseline_optimization.json');
  const baseline = fs.existsSync(baselinePath) ? readJson(baselinePath) : null;

  let offers;
  if (fs.existsSync(OFFERS_FILE())) {
    const parsed = readJson(OFFERS_FILE());
    offers = Array.isArray(parsed.offers) ? parsed.offers : FALLBACK_OFFERS;
  } else {
    offers = FALLBACK_OFFERS;
  }

  const seedCampaignsRequested = !fs.existsSync(CAMPAIGNS_FILE());
  const campaigns = seedCampaignsRequested ? [] : readJson(CAMPAIGNS_FILE()).campaigns || [];

  return {
    customers,
    customersById: new Map(customers.map((c) => [c.customer_id, c])),
    metrics,
    baseline,
    offers,
    campaigns,
    seedCampaignsRequested,
  };
}

export function saveOffers(offers) {
  writeJsonAtomic(OFFERS_FILE(), { offers });
}

export function saveCampaigns(campaigns) {
  writeJsonAtomic(CAMPAIGNS_FILE(), { campaigns });
}
