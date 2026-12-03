"""FastAPI REST service and interactive Fixed-Income & Elasticity Explorer UI."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import numpy as np
from pydantic import BaseModel, Field

from src.data_gen import build_default_market, default_institutional_demand_segments
from src.elasticity import DemandSegment, evaluate_aggregate_demand, solve_market_clearing
from src.market_data import MarketSnapshot
from src.pricer_exact import evaluate_bond_exact
from src.pricer_vectorized import prepare_batch, price_batch_from_curve, price_batch_from_yields
from src.schedule import generate_cash_flows
from src.term_sheet import BondTermSheet

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version="1.0.0",
    description="Deterministic Decimal & vectorized fixed-income valuation and demand elasticity API.",
)


class PriceBondRequest(BaseModel):
    term_sheet: BondTermSheet
    settlement_date: date = date(2026, 6, 15)
    ytm: Decimal | None = None
    clean_price: Decimal | None = None
    include_schedule: bool = True


class BatchPriceRequest(BaseModel):
    term_sheets: list[BondTermSheet] = Field(min_length=1, max_length=50000)
    settlement_date: date = date(2026, 6, 15)
    yields: list[float] | None = None


class ClearingRequest(BaseModel):
    term_sheet: BondTermSheet
    settlement_date: date = date(2026, 6, 15)
    supply_notional: float = Field(gt=0.0)
    segments: list[DemandSegment] | None = None
    min_clean_price: float = Field(default=70.0, gt=0.0)
    max_clean_price: float = Field(default=130.0, gt=0.0)


class StressTestRequest(BaseModel):
    term_sheets: list[BondTermSheet] = Field(min_length=1, max_length=50000)
    settlement_date: date = date(2026, 6, 15)
    parallel_bps: float = 100.0
    twist_bps: float = 0.0
    butterfly_bps: float = 0.0


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine_version": "1.0.0"}


@app.post("/v1/price")
def price_single_bond(req: PriceBondRequest) -> dict[str, Any]:
    if req.ytm is not None and req.clean_price is not None:
        raise HTTPException(status_code=400, detail="Provide at most one of ytm or clean_price.")
    market = build_default_market(req.settlement_date)
    try:
        res = evaluate_bond_exact(
            req.term_sheet,
            req.settlement_date,
            market=market,
            ytm_override=req.ytm,
            clean_price_override=req.clean_price,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    payload: dict[str, Any] = {
        "bond_id": res.bond_id,
        "settlement_date": res.settlement_date.isoformat(),
        "dirty_price": str(res.dirty_price),
        "clean_price": str(res.clean_price),
        "accrued_interest": str(res.accrued_interest),
        "market_value": str(res.market_value),
        "ytm": str(res.ytm),
        "ytc": str(res.ytc) if res.ytc is not None else None,
        "ytp": str(res.ytp) if res.ytp is not None else None,
        "ytw": str(res.ytw),
        "macaulay_duration": str(res.macaulay_duration),
        "modified_duration": str(res.modified_duration),
        "effective_duration": str(res.effective_duration) if res.effective_duration is not None else None,
        "convexity": str(res.convexity),
        "dv01": str(res.dv01),
        "z_spread_bps": str(res.z_spread_bps) if res.z_spread_bps is not None else None,
        "g_spread_bps": str(res.g_spread_bps) if res.g_spread_bps is not None else None,
    }
    if req.include_schedule:
        sched = generate_cash_flows(
            req.term_sheet, valuation_date=req.settlement_date, forward_curve=market.index_curve
        )
        payload["cash_flows"] = [
            {
                "period": cf.period_index,
                "accrual_start": cf.accrual_start.isoformat(),
                "accrual_end": cf.accrual_end.isoformat(),
                "payment_date": cf.payment_date.isoformat(),
                "dcf": str(cf.day_count_fraction),
                "rate": str(cf.annual_coupon_rate),
                "coupon": str(round(cf.coupon_amount, 6)),
                "principal": str(round(cf.principal_amount, 6)),
                "total": str(round(cf.total_cash_flow, 6)),
            }
            for cf in sched
        ]
    return payload


@app.post("/v1/price/batch")
def price_batch(req: BatchPriceRequest) -> dict[str, Any]:
    market = build_default_market(req.settlement_date)
    batch = prepare_batch(req.term_sheets, req.settlement_date, market=market)
    if req.yields is not None:
        if len(req.yields) != len(req.term_sheets):
            raise HTTPException(status_code=400, detail="yields length must match term_sheets length.")
        res = price_batch_from_yields(batch, np.asarray(req.yields, dtype=np.float64))
    else:
        res = price_batch_from_curve(batch, market=market, solve_ytm=True)

    return {
        "count": len(res.bond_ids),
        "total_market_value": round(float(np.sum(res.market_value)), 4),
        "results": [
            {
                "bond_id": res.bond_ids[i],
                "dirty_price": round(float(res.dirty_price[i]), 8),
                "clean_price": round(float(res.clean_price[i]), 8),
                "accrued_interest": round(float(res.accrued_interest[i]), 8),
                "ytm": round(float(res.ytm[i]), 8),
                "modified_duration": round(float(res.modified_duration[i]), 6),
                "convexity": round(float(res.convexity[i]), 6),
                "dv01": round(float(res.dv01[i]), 8),
            }
            for i in range(len(res.bond_ids))
        ],
    }


@app.post("/v1/elasticity/clear")
def clear_demand(req: ClearingRequest) -> dict[str, Any]:
    segments = req.segments or default_institutional_demand_segments()
    try:
        clr = solve_market_clearing(
            req.term_sheet,
            req.settlement_date,
            req.supply_notional,
            segments,
            min_clean_price=req.min_clean_price,
            max_clean_price=req.max_clean_price,
        )
        grid_p = np.linspace(max(req.min_clean_price, clr.clearing_clean_price - 6.0), min(req.max_clean_price, clr.clearing_clean_price + 6.0), 17)
        curve_pts = []
        for p in grid_p:
            q, _, _, _ = evaluate_aggregate_demand(req.term_sheet, req.settlement_date, float(p), segments)
            curve_pts.append({"clean_price": round(float(p), 3), "demand": round(q, 2)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "bond_id": clr.bond_id,
        "supply_notional": clr.supply_notional,
        "clearing_clean_price": round(clr.clearing_clean_price, 6),
        "clearing_dirty_price": round(clr.clearing_dirty_price, 6),
        "clearing_ytm": round(clr.clearing_ytm, 8),
        "oversubscription_at_par": round(clr.oversubscription_at_par, 4),
        "point_price_elasticity": round(clr.point_price_elasticity, 6),
        "arc_price_elasticity_50bp": round(clr.arc_price_elasticity_50bp, 6),
        "yield_elasticity": round(clr.yield_elasticity, 6),
        "issuer_proceeds": round(clr.issuer_proceeds, 2),
        "optimal_revenue_clean_price": round(clr.optimal_revenue_clean_price, 6),
        "optimal_revenue_proceeds": round(clr.optimal_revenue_proceeds, 2),
        "is_fully_subscribed": clr.is_fully_subscribed,
        "segment_allocations": {k: round(v, 2) for k, v in clr.segment_allocations.items()},
        "demand_curve": curve_pts,
    }


@app.post("/v1/stress-test")
def stress_test(req: StressTestRequest) -> dict[str, Any]:
    market = build_default_market(req.settlement_date)
    batch = prepare_batch(req.term_sheets, req.settlement_date, market=market)
    base = price_batch_from_curve(batch, market=market, solve_ytm=False)
    stressed_mkt = MarketSnapshot(
        valuation_date=req.settlement_date,
        benchmark_curve=market.benchmark_curve.shifted(
            parallel_bps=req.parallel_bps,
            twist_bps=req.twist_bps,
            butterfly_bps=req.butterfly_bps,
        ),
        credit_spreads_bps=market.credit_spreads_bps,
        index_curve=market.index_curve,
    )
    stressed = price_batch_from_curve(batch, market=stressed_mkt, solve_ytm=False)
    base_mv = float(np.sum(base.market_value))
    stressed_mv = float(np.sum(stressed.market_value))
    return {
        "count": batch.size,
        "base_market_value": round(base_mv, 4),
        "stressed_market_value": round(stressed_mv, 4),
        "pnl_delta": round(stressed_mv - base_mv, 4),
        "pnl_pct": round(((stressed_mv - base_mv) / base_mv) * 100.0, 6) if base_mv else 0.0,
    }


_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Yubi High-Precision Bond Pricing &amp; Elasticity Workbench</title>
<style>
  :root { --bg:#0b1020; --card:#121933; --border:#25315c; --text:#e8edf9; --muted:#95a3c9; --accent:#4f8cff; --green:#22c55e; }
  * { box-sizing:border-box; font-family:Inter,system-ui,-apple-system,sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:24px; }
  h1 { margin:0 0 6px; font-size:22px; }
  p.sub { margin:0 0 20px; color:var(--muted); font-size:13px; }
  .grid { display:grid; grid-template-columns:360px 1fr; gap:18px; max-width:1260px; margin:0 auto; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  input, select { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:#0d1328; color:var(--text); font-size:13px; }
  button { width:100%; margin-top:14px; padding:10px; border:none; border-radius:8px; background:var(--accent); color:#fff; font-weight:600; cursor:pointer; }
  button:hover { opacity:0.92; }
  .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:16px; }
  .kpi { background:#0d1328; border:1px solid var(--border); border-radius:8px; padding:10px; }
  .kpi .lbl { font-size:11px; color:var(--muted); }
  .kpi .val { font-size:17px; font-weight:700; margin-top:3px; color:var(--green); }
  table { width:100%; border-collapse:collapse; font-size:12px; margin-top:10px; }
  th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--border); }
  th:first-child, td:first-child { text-align:left; }
  svg { width:100%; height:220px; background:#0d1328; border:1px solid var(--border); border-radius:8px; margin-top:10px; }
</style>
</head>
<body>
<div class="grid">
  <div class="card">
    <h1>Yubi Bond Pricer</h1>
    <p class="sub">50-Digit Decimal Valuation &amp; Demand Clearing</p>
    <label>Bond ID</label><input id="bond_id" value="YUBI-AAPLUS-2031" />
    <label>Coupon Rate (decimal, e.g. 0.079)</label><input id="coupon" type="number" step="0.0005" value="0.079" />
    <label>Maturity Date</label><input id="maturity" type="date" value="2031-06-15" />
    <label>Day-Count Convention</label>
    <select id="dcc">
      <option value="ACT/365F">ACT/365F (India FIMMDA)</option>
      <option value="ACT/ACT_ICMA">ACT/ACT_ICMA</option>
      <option value="30/360_US">30/360_US</option>
      <option value="ACT/360">ACT/360</option>
    </select>
    <label>Frequency</label>
    <select id="freq"><option value="2">Semi-Annual (2)</option><option value="1">Annual (1)</option><option value="4">Quarterly (4)</option><option value="0">Zero Coupon (0)</option></select>
    <label>Rating</label>
    <select id="rating"><option value="AAA">AAA</option><option value="AA+" selected>AA+</option><option value="AA">AA</option><option value="A">A</option></select>
    <label>Target YTM Override (blank = market curve)</label><input id="ytm" placeholder="e.g. 0.081" />
    <label>Issue Supply Notional (Elasticity)</label><input id="supply" type="number" value="500000000" />
    <button onclick="runCalc()">Price &amp; Clear Demand</button>
  </div>
  <div class="card">
    <div class="kpis">
      <div class="kpi"><div class="lbl">Clean Price</div><div class="val" id="k_clean">-</div></div>
      <div class="kpi"><div class="lbl">Dirty Price</div><div class="val" id="k_dirty">-</div></div>
      <div class="kpi"><div class="lbl">YTM (%)</div><div class="val" id="k_ytm">-</div></div>
      <div class="kpi"><div class="lbl">Mod Duration / DV01</div><div class="val" id="k_dur">-</div></div>
      <div class="kpi"><div class="lbl">Clearing Price</div><div class="val" id="k_clr">-</div></div>
      <div class="kpi"><div class="lbl">Clearing YTM (%)</div><div class="val" id="k_cym">-</div></div>
      <div class="kpi"><div class="lbl">Price Elasticity Ed</div><div class="val" id="k_ed">-</div></div>
      <div class="kpi"><div class="lbl">Z-Spread (bps)</div><div class="val" id="k_z">-</div></div>
    </div>
    <svg id="chart" viewBox="0 0 680 220"></svg>
    <table><thead><tr><th>#</th><th>Pay Date</th><th>DCF</th><th>Coupon</th><th>Principal</th><th>Total CF</th></tr></thead><tbody id="cf_body"></tbody></table>
  </div>
</div>
<script>
async function runCalc(){
  const ytmRaw = document.getElementById('ytm').value.trim();
  const term = {
    bond_id: document.getElementById('bond_id').value,
    issue_date: '2026-06-15',
    maturity_date: document.getElementById('maturity').value,
    coupon_rate: document.getElementById('coupon').value,
    frequency: parseInt(document.getElementById('freq').value),
    day_count: document.getElementById('dcc').value,
    rating: document.getElementById('rating').value,
    face_value: "100"
  };
  const pRes = await fetch('/v1/price', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({term_sheet:term, settlement_date:'2026-06-15', ytm: ytmRaw ? ytmRaw : null})}).then(r=>r.json());
  const cRes = await fetch('/v1/elasticity/clear', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({term_sheet:term, settlement_date:'2026-06-15', supply_notional:parseFloat(document.getElementById('supply').value)})}).then(r=>r.json());
  document.getElementById('k_clean').textContent = parseFloat(pRes.clean_price).toFixed(4);
  document.getElementById('k_dirty').textContent = parseFloat(pRes.dirty_price).toFixed(4);
  document.getElementById('k_ytm').textContent = (parseFloat(pRes.ytm)*100).toFixed(4)+'%';
  document.getElementById('k_dur').textContent = parseFloat(pRes.modified_duration).toFixed(3)+' / '+parseFloat(pRes.dv01).toFixed(4);
  document.getElementById('k_z').textContent = pRes.z_spread_bps ? parseFloat(pRes.z_spread_bps).toFixed(1) : 'N/A';
  document.getElementById('k_clr').textContent = cRes.clearing_clean_price.toFixed(4);
  document.getElementById('k_cym').textContent = (cRes.clearing_ytm*100).toFixed(4)+'%';
  document.getElementById('k_ed').textContent = cRes.point_price_elasticity.toFixed(3);
  document.getElementById('cf_body').innerHTML = (pRes.cash_flows||[]).slice(0,10).map(cf=>`<tr><td>${cf.period}</td><td>${cf.payment_date}</td><td>${parseFloat(cf.dcf).toFixed(4)}</td><td>${parseFloat(cf.coupon).toFixed(4)}</td><td>${parseFloat(cf.principal).toFixed(2)}</td><td>${parseFloat(cf.total).toFixed(4)}</td></tr>`).join('');
  const pts = cRes.demand_curve || [];
  if(pts.length){
    const xs = pts.map(p=>p.clean_price), ys = pts.map(p=>p.demand);
    const minX=Math.min(...xs), maxX=Math.max(...xs), maxY=Math.max(...ys, cRes.supply_notional)*1.05;
    const sx = x=> 45 + ((x-minX)/(maxX-minX||1))*605;
    const sy = y=> 195 - (y/maxY)*170;
    const path = pts.map((p,i)=>(i===0?'M':'L')+sx(p.clean_price).toFixed(1)+','+sy(p.demand).toFixed(1)).join(' ');
    const sySup = sy(cRes.supply_notional).toFixed(1);
    document.getElementById('chart').innerHTML = `<line x1="45" y1="${sySup}" x2="650" y2="${sySup}" stroke="#f59e0b" stroke-dasharray="5,4"/><path d="${path}" fill="none" stroke="#4f8cff" stroke-width="2.5"/><circle cx="${sx(cRes.clearing_clean_price)}" cy="${sy(cRes.supply_notional)}" r="5" fill="#22c55e"/><text x="50" y="20" fill="#95a3c9" font-size="11">Aggregate Demand Curve Q(P) vs Supply (orange) | Clearing P* = ${cRes.clearing_clean_price.toFixed(3)}</text>`;
  }
}
runCalc();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def ui_index() -> str:
    return _UI_HTML
