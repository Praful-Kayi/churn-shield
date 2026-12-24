/**
 * Campaign report exports: CSV (metrics table) and PDF (A/B experiment report).
 * Monetary values are rendered in Indian Rupees with the "INR" prefix so the
 * reports open cleanly in Excel and standard PDF fonts (the rupee glyph is not
 * part of the built-in PDF font set).
 */
import PDFDocument from 'pdfkit';

export function inr(n) {
  const v = Math.round(Number(n) || 0);
  return `INR ${v.toLocaleString('en-IN')}`;
}

function pct(x, digits = 2) {
  return `${(Number(x) || 0).toFixed(digits)}%`;
}

function csvCell(value) {
  const s = value === null || value === undefined ? '' : String(value);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function campaignCsv(campaign) {
  const r = campaign.results || {};
  const rows = [
    ['Section', 'Metric', 'Value', 'Unit'],
    ['Campaign', 'Campaign ID', campaign.id, ''],
    ['Campaign', 'Campaign name', campaign.name, ''],
    ['Campaign', 'Created at', campaign.created_at, 'ISO 8601'],
    ['Campaign', 'Offer', campaign.offer?.name || '', ''],
    ['Campaign', 'Offer ID', campaign.offer?.id || '', ''],
    ['Campaign', 'Offer type', campaign.offer?.type || '', ''],
    ['Campaign', 'Discount %', campaign.offer?.discount_pct ?? '', '%'],
    ['Campaign', 'Duration', campaign.offer?.duration_months ?? '', 'months'],
    ['Campaign', 'Fixed cost per customer', Math.round(campaign.offer?.fixed_cost_inr ?? 0), 'INR'],
    ['Campaign', 'Effectiveness multiplier', campaign.offer?.effectiveness ?? '', 'x'],
    ['Campaign', 'Target segment', campaign.target?.segment || 'all', ''],
    ['Campaign', 'Min churn risk', campaign.target?.min_risk ?? '', 'probability'],
    ['Campaign', 'Min uplift', campaign.target?.min_uplift ?? '', 'probability'],
    ['Campaign', 'Split ratio (treatment share)', r.split_ratio ?? '', 'share'],
    ['Campaign', 'Random seed', r.seed ?? '', ''],
    ['Campaign', 'Currency', 'INR', ''],
    ['Campaign', 'Horizon', r.horizon_months ?? 12, 'months'],
    ['Campaign', 'Gross margin', r.margin ?? 0.65, 'share'],
    ['Results', 'Targeted customers', r.targeted_customers ?? 0, 'customers'],
    ['Results', 'Treatment arm customers', r.arms?.treatment?.n ?? 0, 'customers'],
    ['Results', 'Control arm customers', r.arms?.control?.n ?? 0, 'customers'],
    ['Results', 'Treatment retained', r.arms?.treatment?.retained ?? 0, 'customers'],
    ['Results', 'Control retained', r.arms?.control?.retained ?? 0, 'customers'],
    ['Results', 'Treatment retention rate', (r.arms?.treatment?.retention_rate ?? 0) * 100, '%'],
    ['Results', 'Control retention rate', (r.arms?.control?.retention_rate ?? 0) * 100, '%'],
    ['Results', 'Absolute lift', r.absolute_lift_pp ?? 0, 'percentage points'],
    ['Results', 'Relative lift', r.relative_lift_pct ?? 0, '%'],
    ['Results', 'Incremental retained customers', r.incremental_retained_customers ?? 0, 'customers'],
    ['Results', 'Incremental revenue', Math.round(r.incremental_revenue_inr ?? 0), 'INR'],
    ['Results', 'Incentive spend (observed, treated arm)', Math.round(r.observed_incentive_spend_inr ?? 0), 'INR'],
    ['Results', 'Incentive spend (full rollout)', Math.round(r.incentive_spend_inr ?? 0), 'INR'],
    ['Results', 'Net incremental value', Math.round(r.net_incremental_value_inr ?? 0), 'INR'],
    ['Results', 'ROI', r.roi_pct ?? 0, '%'],
    ['Results', 'Cost per incremental retained customer', r.cost_per_incremental_retained_inr ?? '', 'INR'],
    ['Results', 'Average CLV', Math.round(r.avg_clv_inr ?? 0), 'INR'],
    ['Significance', 'z-score', r.z_score ?? 0, ''],
    ['Significance', 'p-value', r.p_value ?? 0, ''],
    ['Significance', 'Confidence level', (r.confidence_level ?? 0.95) * 100, '%'],
    ['Significance', 'Lift CI lower bound', r.ci_lift_pct?.[0] ?? 0, 'percentage points'],
    ['Significance', 'Lift CI upper bound', r.ci_lift_pct?.[1] ?? 0, 'percentage points'],
    ['Significance', 'Statistically significant', r.statistically_significant ? 'yes' : 'no', ''],
    ['Significance', 'Interpretation', r.significance_label || '', ''],
  ];
  const csv = rows.map((row) => row.map(csvCell).join(',')).join('\r\n');
  // UTF-8 BOM so Excel renders Indian digit grouping and text correctly
  return `\uFEFF${csv}\r\n`;
}

export function streamCampaignPdf(res, campaign) {
  const r = campaign.results || {};
  const offer = campaign.offer || {};
  const target = campaign.target || {};
  const doc = new PDFDocument({
    size: 'A4',
    margin: 48,
    info: {
      Title: `ChurnShield A/B Campaign Report - ${campaign.name}`,
      Author: 'ChurnShield',
      Subject: 'Retention campaign results and incremental revenue (INR)',
    },
  });
  res.setHeader('Content-Type', 'application/pdf');
  res.setHeader(
    'Content-Disposition',
    `attachment; filename="churnshield-campaign-${campaign.id}.pdf"`,
  );
  doc.pipe(res);

  const pageWidth = doc.page.width - doc.page.margins.left - doc.page.margins.right;
  const left = doc.page.margins.left;

  // Header band
  doc.save();
  doc.rect(0, 0, doc.page.width, 96).fill('#0b1f33');
  doc.fillColor('#4fd1c5').font('Helvetica-Bold').fontSize(10).text('CHURNSHIELD', left, 30, { characterSpacing: 1.5 });
  doc.fillColor('#ffffff').font('Helvetica-Bold').fontSize(20).text('A/B Campaign Report', left, 44);
  doc.fillColor('#9fb3c8').font('Helvetica').fontSize(9).text('Retention experimentation  |  Uplift-modelled campaign analytics  |  Currency: Indian Rupees (INR)', left, 72);
  doc.restore();

  let y = 118;

  const section = (title) => {
    doc.fillColor('#0b1f33').font('Helvetica-Bold').fontSize(12).text(title, left, y);
    y += 18;
    doc.moveTo(left, y).lineTo(left + pageWidth, y).strokeColor('#d7dee8').lineWidth(1).stroke();
    y += 10;
  };

  const kv = (label, value, labelWidth = 190) => {
    doc.fillColor('#5b6b7c').font('Helvetica').fontSize(9.5).text(label, left, y, { width: labelWidth });
    doc.fillColor('#122233').font('Helvetica-Bold').fontSize(9.5).text(String(value), left + labelWidth, y, { width: pageWidth - labelWidth });
    y += 15;
  };

  // Campaign meta
  doc.fillColor('#122233').font('Helvetica-Bold').fontSize(14).text(campaign.name, left, y, { width: pageWidth });
  y += 20;
  kv('Campaign ID', campaign.id);
  kv('Created', String(campaign.created_at || '').replace('T', ' ').slice(0, 19) + ' UTC');
  kv('Status', campaign.status || 'completed');
  y += 8;

  section('1. Offer configuration');
  kv('Offer', `${offer.name || 'n/a'} (${offer.id || 'n/a'})`);
  kv('Offer type', offer.type || 'n/a');
  kv('Discount', `${offer.discount_pct ?? 0}% for ${offer.duration_months ?? 0} months`);
  kv('Fixed incentive cost', inr(offer.fixed_cost_inr));
  kv('Effectiveness multiplier', `${offer.effectiveness ?? 0}x modelled uplift`);
  y += 8;

  section('2. Target population and experiment design');
  kv('Target segment', target.segment === 'all' || !target.segment ? 'All customers' : target.segment);
  kv('Minimum churn risk', `${((target.min_risk ?? 0) * 100).toFixed(0)}%`);
  kv('Minimum uplift', `${((target.min_uplift ?? 0) * 100).toFixed(1)}%`);
  kv('Contract filter', target.contract && target.contract !== 'all' ? target.contract : 'Any');
  kv('Targeted customers', r.targeted_customers ?? 0);
  kv('Randomisation', `Treatment ${r.arms?.treatment?.n ?? 0} / Control ${r.arms?.control?.n ?? 0} (treatment share ${((r.split_ratio ?? 0) * 100).toFixed(0)}%, seed ${r.seed ?? 'n/a'})`);
  kv('Horizon / margin', `${r.horizon_months ?? 12} months / ${((r.margin ?? 0.65) * 100).toFixed(0)}% gross margin`);
  y += 8;

  // Results table
  section('3. Arm comparison');
  const cols = [left, left + 190, left + 290, left + 390];
  doc.fillColor('#5b6b7c').font('Helvetica-Bold').fontSize(9);
  doc.text('Metric', cols[0], y, { width: 185 });
  doc.text('Treatment', cols[1], y, { width: 95 });
  doc.text('Control', cols[2], y, { width: 95 });
  doc.text('Difference', cols[3], y, { width: 105 });
  y += 15;
  doc.moveTo(left, y).lineTo(left + pageWidth, y).strokeColor('#d7dee8').stroke();
  y += 6;

  const t = r.arms?.treatment || {};
  const c = r.arms?.control || {};
  const tableRows = [
    ['Customers', String(t.n ?? 0), String(c.n ?? 0), ''],
    ['Retained customers', String(t.retained ?? 0), String(c.retained ?? 0), String((t.retained ?? 0) - (c.retained ?? 0))],
    ['Retention rate', pct((t.retention_rate ?? 0) * 100), pct((c.retention_rate ?? 0) * 100), `${(r.absolute_lift_pp ?? 0) >= 0 ? '+' : ''}${r.absolute_lift_pp ?? 0} pp`],
    ['Retained value', inr(t.retained_value_inr), inr(c.retained_value_inr), ''],
    ['Incentive spend', inr(t.incentive_inr), inr(0), ''],
  ];
  doc.font('Helvetica').fontSize(9.5);
  for (const row of tableRows) {
    doc.fillColor('#122233');
    doc.text(row[0], cols[0], y, { width: 185 });
    doc.text(row[1], cols[1], y, { width: 95 });
    doc.text(row[2], cols[2], y, { width: 95 });
    doc.text(row[3], cols[3], y, { width: 105 });
    y += 15;
  }
  y += 10;

  // Retention bars
  const barMax = pageWidth - 120;
  const drawBar = (label, rate, color) => {
    doc.fillColor('#5b6b7c').font('Helvetica').fontSize(9).text(label, left, y + 2, { width: 80 });
    doc.roundedRect(left + 84, y, barMax * Math.max(0.02, Math.min(1, rate)), 12, 3).fill(color);
    doc.fillColor('#122233').font('Helvetica-Bold').fontSize(9).text(pct(rate * 100), left + 84 + barMax * Math.max(0.02, Math.min(1, rate)) + 6, y + 2, { width: 60 });
    y += 20;
  };
  drawBar('Treatment', t.retention_rate ?? 0, '#0f9d8f');
  drawBar('Control', c.retention_rate ?? 0, '#8aa0b5');
  y += 8;

  section('4. Incremental impact (INR)');
  const impactRows = [
    ['Absolute lift', `${(r.absolute_lift_pp ?? 0) >= 0 ? '+' : ''}${r.absolute_lift_pp ?? 0} percentage points`],
    ['Relative lift', `${(r.relative_lift_pct ?? 0) >= 0 ? '+' : ''}${r.relative_lift_pct ?? 0}%`],
    ['Incremental retained customers', String(r.incremental_retained_customers ?? 0)],
    ['Incremental revenue', inr(r.incremental_revenue_inr)],
    ['Incentive spend (full rollout)', inr(r.incentive_spend_inr)],
    ['Net incremental value', inr(r.net_incremental_value_inr)],
    ['ROI', `${(r.roi_pct ?? 0) >= 0 ? '+' : ''}${r.roi_pct ?? 0}%`],
    ['Cost per incremental retained customer', r.cost_per_incremental_retained_inr === null ? 'n/a' : inr(r.cost_per_incremental_retained_inr)],
    ['Average customer lifetime value', inr(r.avg_clv_inr)],
  ];
  for (const [label, value] of impactRows) kv(label, value);
  y += 8;

  section('5. Statistical significance');
  kv('z-score (two-proportion test)', String(r.z_score ?? 0));
  kv('p-value', String(r.p_value ?? 1));
  kv('Confidence level', `${((r.confidence_level ?? 0.95) * 100).toFixed(0)}%`);
  kv('Lift confidence interval', `${r.ci_lift_pct?.[0] ?? 0} pp to ${r.ci_lift_pct?.[1] ?? 0} pp`);
  kv('Decision', r.statistically_significant ? 'Statistically significant' : 'Not statistically significant');
  kv('Interpretation', r.significance_label || 'n/a');
  y += 10;

  doc.fillColor('#5b6b7c').font('Helvetica-Oblique').fontSize(8.5).text(
    `Note: ${r.note || 'Simulated A/B experiment.'} All values in Indian Rupees (INR). Generated by ChurnShield.`,
    left, y, { width: pageWidth },
  );

  // Footer on every page
  const range = doc.bufferedPageRange();
  for (let i = 0; i < range.count; i += 1) {
    doc.switchToPage(range.start + i);
    doc.fillColor('#8aa0b5').font('Helvetica').fontSize(8).text(
      `ChurnShield  |  ${campaign.id}  |  Page ${i + 1} of ${range.count}`,
      left, doc.page.height - 34, { width: pageWidth, align: 'center', lineBreak: false },
    );
  }

  doc.end();
}
