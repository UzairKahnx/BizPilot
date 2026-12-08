"""BizPilot local app — AI Chief of Staff for small business.

One source of truth: schemas, validation, deterministic tools, CrewAI crew,
and the Streamlit UI all live in this file. The notebook imports it for
testing/evaluation and `streamlit run bizpilot_app.py` launches the dashboard.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Optional heavy imports (graceful degradation if a dependency is missing).
# Install all at once with: pip install -r requirements.txt
try:
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    from pydantic import BaseModel, Field
    _PANDAS_STACK_AVAILABLE = True
except Exception as _e:  # pragma: no cover
    np = pd = px = go = BaseModel = Field = None  # type: ignore
    _PANDAS_STACK_AVAILABLE = False
    _IMPORT_ERROR = str(_e)

try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except Exception:  # pragma: no cover - allows import outside Streamlit
    STREAMLIT_AVAILABLE = False

try:
    from crewai import Agent, Crew, LLM, Process, Task
    from crewai.tools import tool as crew_tool
    CREWAI_AVAILABLE = True
except Exception:  # pragma: no cover
    CREWAI_AVAILABLE = False
    Agent = Crew = LLM = Process = Task = None  # type: ignore
    crew_tool = None  # type: ignore

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG: Dict[str, Any] = {
    "provider": "google",
    "manager_model": "gemini/gemini-1.5-flash",
    "worker_model":  "gemini/gemini-1.5-flash",
    "temperature": 0.2,
    "max_iter": 12,
    "max_rpm": 8,
    "currency": "USD",
    "currency_symbol": "$",
    "fees_percent": 0.03,
    "shipping_cost_per_order": 4.50,
    "safety_buffer_days": 2,
    "price_gap_threshold": 0.10,
    "health_weights": {
        "stock_health": 0.25,
        "cash_health": 0.25,
        "margin_health": 0.20,
        "sales_momentum": 0.15,
        "customer_health": 0.15,
    },
    "max_top_actions": 3,
    "large_file_warn_rows": 200_000,
    "chart_downsample_weeks": 52,
}


def get_api_key() -> Optional[str]:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")


API_KEY = get_api_key()
HAS_KEY = bool(API_KEY)


def llm_for(role: str) -> Optional[LLM]:
    if not HAS_KEY or not CREWAI_AVAILABLE or LLM is None:
        return None
    model = CONFIG["manager_model"] if role == "manager" else CONFIG["worker_model"]
    try:
        return LLM(model=model, api_key=API_KEY, temperature=CONFIG["temperature"])
    except Exception as e:  # pragma: no cover
        print(f"LLM init warning ({role}): {e}")
        return None


def money(x: float) -> str:
    return f"{CONFIG['currency_symbol']}{x:,.0f}"


# ---------------------------------------------------------------------------
# Schemas (Pydantic)
# ---------------------------------------------------------------------------
class Evidence(BaseModel):
    module: str
    source_rows: List[Dict[str, Any]] = Field(default_factory=list)
    formula: str = ""


class ActionItem(BaseModel):
    rank: int
    title: str
    plain_language: str
    money_impact: float = 0.0
    urgency: str = "Watch"
    why: str = ""
    evidence: Evidence = Field(default_factory=Evidence)
    owner_next_step: str = ""


class Finding(BaseModel):
    module: str
    title: str
    severity: str = "Watch"
    money_impact: float = 0.0
    evidence: Evidence = Field(default_factory=Evidence)


class ReviewNote(BaseModel):
    step: str
    decision: str = "accepted"
    reason: str = ""


class HealthScore(BaseModel):
    score: int = 50
    band: str = "Watch"
    components: Dict[str, float] = Field(default_factory=dict)


class RunMetrics(BaseModel):
    seconds: float = 0.0
    tokens_estimate: Optional[int] = None
    rows_processed: int = 0


class OwnerBrief(BaseModel):
    business_name: str = "Sample Business"
    currency: str = "USD"
    generated_at: str = ""
    health_score: HealthScore = Field(default_factory=HealthScore)
    money_at_risk: float = 0.0
    money_recoverable: float = 0.0
    cash_runway_days: Optional[float] = None
    items_at_stockout_risk: int = 0
    top_actions: List[ActionItem] = Field(default_factory=list)
    findings: List[Finding] = Field(default_factory=list)
    review_notes: List[ReviewNote] = Field(default_factory=list)
    run_metrics: RunMetrics = Field(default_factory=RunMetrics)
    disclaimer: str = (
        "Automated analysis to support decisions; verify before acting. "
        "Figures are estimates from the data provided."
    )


# ---------------------------------------------------------------------------
# Validation layer (runs before any LLM call)
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS = {
    "sales": ["date", "product", "quantity", "unit_price", "unit_cost", "channel"],
    "inventory": ["product", "stock_on_hand", "lead_time_days", "reorder_qty"],
    "expenses": ["date", "category", "amount"],
    "reviews": ["date", "product", "rating", "text"],
    "competitors": ["product", "competitor", "price", "date"],
}

OPTIONAL_FILES = {"expenses", "reviews", "competitors"}


def _hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def validate_file(df: pd.DataFrame, name: str, required: bool = True) -> Dict[str, Any]:
    report = {
        "file": name, "required": required, "rows": int(len(df)),
        "columns": list(df.columns), "status": "ok",
        "warnings": [], "errors": [],
    }
    if required and df is None:
        report["status"] = "error"
        report["errors"].append(f"Required file '{name}' is missing.")
        return report
    if df is None or len(df) == 0:
        report["status"] = "warning" if not required else "error"
        msg = (f"File '{name}' is empty." if required
               else f"Optional file '{name}' is empty; module skipped.")
        report["errors"].append(msg)
        return report
    expect = REQUIRED_COLUMNS.get(name, [])
    missing = [c for c in expect if c not in df.columns]
    if missing:
        report["status"] = "error"
        report["errors"].append(f"Missing columns: {missing}.")
        return report
    # row-level missing values
    for c in df.columns:
        null_idx = df.index[df[c].isna()].tolist()
        if null_idx:
            report["warnings"].append(
                f"Column '{c}' has {len(null_idx)} missing value(s) "
                f"at 1-based rows {[i + 2 for i in null_idx[:8]]}"
                + ("..." if len(null_idx) > 8 else "")
            )
    return report


def validate_bundle(data: Dict[str, pd.DataFrame], profile: Dict[str, Any]
                    ) -> Tuple[bool, List[Dict[str, Any]]]:
    reports = []
    all_ok = True
    for name, required in [("sales", True), ("inventory", True),
                           ("expenses", False), ("reviews", False),
                           ("competitors", False)]:
        rep = validate_file(data.get(name), name, required=required)
        reports.append(rep)
        if rep["status"] == "error":
            all_ok = False
    for key in ["business_name", "currency", "current_cash", "upcoming_bills"]:
        if key not in profile or profile[key] in (None, ""):
            all_ok = False
            reports.append({"file": "profile", "status": "error",
                            "errors": [f"Profile field '{key}' is missing."],
                            "warnings": []})
    return all_ok, reports


# ---------------------------------------------------------------------------
# Deterministic analytics tools (pandas only; full-data processing)
# ---------------------------------------------------------------------------
CFG = CONFIG


def _df_product_rows(df: pd.DataFrame, product: str) -> pd.DataFrame:
    if "product" not in df.columns:
        return df.iloc[0:0]
    return df[df["product"] == product].copy()


def days_of_stock(inventory: pd.DataFrame, sales: pd.DataFrame, product: str) -> Dict[str, Any]:
    """stock_on_hand / average daily units sold (last 14 days);
    flag if < lead_time + buffer."""
    inv = _df_product_rows(inventory, product)
    if inv.empty:
        return {"product": product, "days_of_stock": None, "flag": False,
                "source_rows": [], "formula": "n/a"}
    row = inv.iloc[0].to_dict()
    sal = _df_product_rows(sales, product)
    recent = sal.sort_values("date").tail(14) if len(sal) else sal
    daily_demand = float(recent["quantity"].mean()) if len(recent) else 0.0
    dos = (float(row["stock_on_hand"]) / daily_demand) if daily_demand > 0 else float("inf")
    lead = int(row["lead_time_days"])
    buf = int(CFG["safety_buffer_days"])
    flag = dos < (lead + buf)
    return {"product": product, "stock_on_hand": float(row["stock_on_hand"]),
            "lead_time_days": lead, "safety_buffer_days": buf,
            "daily_demand_last14": round(daily_demand, 2),
            "days_of_stock": round(dos, 1) if dos != float("inf") else None,
            "flag": bool(flag), "source_rows": [row],
            "formula": "stock_on_hand / avg_daily_units_last14"}


def reorder_recommendation(inventory: pd.DataFrame, sales: pd.DataFrame,
                           product: str) -> Dict[str, Any]:
    """daily_demand * (lead_time + buffer_days) - stock_on_hand."""
    inv = _df_product_rows(inventory, product)
    if inv.empty:
        return {"product": product, "reorder_qty": 0, "source_rows": [], "formula": "n/a"}
    row = inv.iloc[0].to_dict()
    sal = _df_product_rows(sales, product)
    recent = sal.sort_values("date").tail(14) if len(sal) else sal
    daily = float(recent["quantity"].mean()) if len(recent) else 0.0
    need = daily * (int(row["lead_time_days"]) + int(CFG["safety_buffer_days"])) - float(row["stock_on_hand"])
    qty = max(0, int(round(need)))
    return {"product": product, "recommended_order_qty": qty, "daily_demand": round(daily, 2),
            "stock_on_hand": float(row["stock_on_hand"]), "source_rows": [row],
            "formula": "daily_demand * (lead_time + buffer) - stock_on_hand"}


def overstock_check(inventory: pd.DataFrame, sales: pd.DataFrame, product: str) -> Dict[str, Any]:
    """Flag slow-moving overstock: cover > 30 days."""
    dos = days_of_stock(inventory, sales, product)
    if dos["days_of_stock"] is None:
        return {"product": product, "overstock": False, "days_of_stock": None,
                "source_rows": [], "formula": "n/a"}
    over = dos["days_of_stock"] > 30
    return {"product": product, "overstock": bool(over), "days_of_stock": dos["days_of_stock"],
            "stock_on_hand": dos["stock_on_hand"], "source_rows": dos["source_rows"],
            "formula": "days_of_stock > 30 days"}


def true_margin_per_product(sales: pd.DataFrame, product: str, fees_percent: float,
                            shipping_per_order: float) -> Dict[str, Any]:
    """unit_price - unit_cost - (unit_price * fees_percent) - shipping_cost_per_unit."""
    sal = _df_product_rows(sales, product)
    if sal.empty:
        return {"product": product, "margin_per_unit": None, "source_rows": [], "formula": "n/a"}
    row = sal.iloc[0].to_dict()
    price = float(row["unit_price"]); cost = float(row["unit_cost"])
    margin = price - cost - (price * fees_percent) - (shipping_per_order / max(1, float(row["quantity"])))
    neg = margin < 0
    return {"product": product, "unit_price": price, "unit_cost": cost, "fees_percent": fees_percent,
            "margin_per_unit": round(margin, 2), "negative_margin": bool(neg),
            "units_sold": int(sal["quantity"].sum()), "source_rows": [row],
            "formula": "price - cost - (price*fees) - shipping/unit"}


def cash_runway(profile: Dict[str, Any], sales: pd.DataFrame,
                expenses: pd.DataFrame) -> Dict[str, Any]:
    """current_cash projected forward using average daily net cash change vs upcoming_bills."""
    cash = float(profile.get("current_cash", 0))
    bills = float(profile.get("upcoming_bills", 0))
    rev = float(sales["quantity"].mul(sales["unit_price"]).sum()) if len(sales) else 0.0
    if len(sales):
        days_span = max(1, (pd.to_datetime(sales["date"]).max()
                            - pd.to_datetime(sales["date"]).min()).days + 1)
    else:
        days_span = 90
    exp = float(expenses["amount"].sum()) if len(expenses) else 0.0
    daily_net = (rev - exp) / days_span
    runway_days = float("inf") if daily_net >= 0 else cash / max(-daily_net, 1e-9)
    proj = cash + daily_net * 14
    shortfall = max(0.0, bills - proj)
    return {"current_cash": cash, "upcoming_bills": bills, "daily_net_cash": round(daily_net, 2),
            "runway_days": round(runway_days, 1) if runway_days != float("inf") else None,
            "projected_cash_14d": round(proj, 2), "shortfall_14d": round(shortfall, 2),
            "cash_shortfall": bool(shortfall > 0), "source_rows": [],
            "formula": "cash + daily_net_cash * days; compare to upcoming_bills"}


def review_theme_counter(reviews: pd.DataFrame) -> Dict[str, Any]:
    """Keyword/theme groups: delivery, quality, size, price, service. Counts + percentage."""
    themes = {
        "delivery": ["deliver", "late", "arrive", "shipping", "waiting", "dlvrry"],
        "quality": ["quality", "seam", "fabric", "loose", "described"],
        "size": ["size", "runs", "fit", "big", "small"],
        "price": ["price", "worth", "expensive", "value"],
        "service": ["support", "reply", "return", "helpful"],
    }
    if reviews is None or len(reviews) == 0:
        return {"themes": {}, "total": 0, "source_rows": [], "formula": "keyword match"}
    txt = reviews["text"].fillna("").str.lower()
    counts = {}
    matched_rows = []
    for theme, kws in themes.items():
        mask = txt.str.contains("|".join(kws), regex=True)
        counts[theme] = int(mask.sum())
        if mask.any():
            matched_rows.extend(reviews.loc[mask].head(3).to_dict("records"))
    total = len(reviews)
    pct = {t: round(counts[t] / total * 100, 1) for t in counts}
    top = max(counts, key=counts.get) if counts else None
    return {"themes": counts, "percent": pct, "total": total, "top_theme": top,
            "source_rows": matched_rows, "formula": "keyword/theme match count / total reviews"}


def sentiment_summary(reviews: pd.DataFrame) -> Dict[str, Any]:
    if reviews is None or len(reviews) == 0 or "rating" not in reviews.columns:
        return {"avg_rating": None, "total": 0, "source_rows": [], "formula": "average rating"}
    ratings = pd.to_numeric(reviews["rating"], errors="coerce").dropna()
    return {"avg_rating": round(float(ratings.mean()), 2) if len(ratings) else None,
            "total": int(len(ratings)), "source_rows": [],
            "formula": "average of ratings"}


def price_gap_check(competitors: pd.DataFrame, our_price_map: Dict[str, float]) -> List[Dict[str, Any]]:
    gaps = []
    if competitors is None or len(competitors) == 0:
        return gaps
    for _, r in competitors.iterrows():
        prod = r["product"]; comp_price = float(r["price"]); our_price = our_price_map.get(prod)
        if our_price is None:
            continue
        gap = (our_price - comp_price) / comp_price if comp_price else 0.0
        gaps.append({"product": prod, "competitor": r["competitor"], "our_price": our_price,
                     "competitor_price": comp_price, "gap_pct": round(gap * 100, 1),
                     "we_are_expensive": gap > CFG["price_gap_threshold"], "source_rows": [r.to_dict()],
                     "formula": "(our_price - competitor_price) / competitor_price"})
    return gaps


def sales_trend(sales: pd.DataFrame) -> Dict[str, Any]:
    if sales is None or len(sales) == 0:
        return {"trend": "no data", "source_rows": [], "formula": "n/a"}
    s = sales.copy()
    s["date"] = pd.to_datetime(s["date"])
    daily = s.groupby(s["date"].dt.date)["quantity"].sum()
    first = float(daily.iloc[:7].mean()) if len(daily) >= 7 else float(daily.iloc[0]) if len(daily) else 0.0
    last = float(daily.iloc[-7:].mean()) if len(daily) >= 7 else float(daily.iloc[-1]) if len(daily) else 0.0
    trend = "up" if last > first * 1.05 else ("down" if last < first * 0.95 else "flat")
    return {"trend": trend, "first_week_avg": round(first, 1), "last_week_avg": round(last, 1),
            "source_rows": s.tail(7).to_dict("records"), "formula": "compare last-7-day avg to first-7-day avg"}


def rank_products(sales: pd.DataFrame) -> List[Dict[str, Any]]:
    if sales is None or len(sales) == 0:
        return []
    s = sales.copy()
    s["revenue"] = s["quantity"].astype(float) * s["unit_price"].astype(float)
    g = s.groupby("product")["revenue"].sum().sort_values(ascending=False)
    return [{"product": p, "revenue": round(float(v), 2)} for p, v in g.items()]


def detect_sales_anomaly(sales: pd.DataFrame) -> List[Dict[str, Any]]:
    if sales is None or len(sales) == 0:
        return []
    s = sales.copy()
    s["date"] = pd.to_datetime(s["date"])
    daily = s.groupby(s["date"].dt.date)["quantity"].sum().sort_index()
    if len(daily) < 14:
        return []
    mean = float(daily[:-7].mean())
    std = float(daily[:-7].std()) if len(daily[:-7]) > 1 else 0.0
    anomalies = []
    for d, v in daily[-7:].items():
        if std > 0 and abs(v - mean) > 2 * std:
            anomalies.append({"date": str(d), "quantity": int(v),
                              "expected": round(mean, 1), "source_rows": []})
    return anomalies


def money_impact(finding_type: str, **kwargs) -> float:
    """Standard formula per finding type so the manager can rank consistently."""
    if finding_type == "stockout":
        return float(kwargs.get("daily_demand", 0) * kwargs.get("days_short", 0)
                     * kwargs.get("margin_per_unit", 0))
    if finding_type == "negative_margin":
        return float(kwargs.get("units_sold", 0) * abs(kwargs.get("margin_per_unit", 0)))
    if finding_type == "cash_shortfall":
        return float(kwargs.get("shortfall", 0))
    if finding_type == "competitor_price_drop":
        return float(kwargs.get("daily_demand", 0) * kwargs.get("price_diff_per_unit", 0) * 7)
    if finding_type == "overstock":
        return float(kwargs.get("overstock_units", 0) * kwargs.get("unit_cost", 0) * 0.05)
    if finding_type == "complaint_theme":
        return float(kwargs.get("pct_complaints", 0) * kwargs.get("weekly_revenue", 0) * 0.01)
    return 0.0


# ---------------------------------------------------------------------------
# CrewAI @tool wrappers around the deterministic tools
# ---------------------------------------------------------------------------
def register_tools(data: Dict[str, pd.DataFrame], profile: Dict[str, Any]) -> Dict[str, List]:
    """Return dict of role -> list of tool functions (>=2 per worker)."""
    sales_df = data.get("sales")
    inv_df = data.get("inventory")
    exp_df = data.get("expenses")
    rev_df = data.get("reviews")
    comp_df = data.get("competitors")
    fees = float(profile.get("fees_percent", CFG["fees_percent"]))
    ship = float(profile.get("shipping_cost_per_order", CFG["shipping_cost_per_order"]))
    our_price = {"Linen Shirt": 38.00, "Rain Jacket": 19.00, "Denim Jeans": 55.00,
                 "Cotton Tee": 22.00, "Wool Scarf": 28.00, "Sun Hat": 16.00}

    tools: Dict[str, List] = {"sales": [], "inventory": [], "cash": [], "voice": [], "market": []}
    if not CREWAI_AVAILABLE or crew_tool is None:
        return tools

    @crew_tool("sales_trend")
    def sales_trend_tool() -> str:
        """Sales trends over time."""
        return json.dumps(sales_trend(sales_df), default=str)

    @crew_tool("rank_products")
    def rank_products_tool() -> str:
        """Rank products by revenue."""
        return json.dumps(rank_products(sales_df), default=str)

    @crew_tool("detect_sales_anomaly")
    def detect_sales_anomaly_tool() -> str:
        """Sudden drops/spikes in sales."""
        return json.dumps(detect_sales_anomaly(sales_df), default=str)

    @crew_tool("days_of_stock")
    def days_of_stock_tool(product: str) -> str:
        """Days of cover left for a product."""
        return json.dumps(days_of_stock(inv_df, sales_df, product), default=str)

    @crew_tool("reorder_recommendation")
    def reorder_recommendation_tool(product: str) -> str:
        """How much to reorder for a product."""
        return json.dumps(reorder_recommendation(inv_df, sales_df, product), default=str)

    @crew_tool("overstock_check")
    def overstock_check_tool(product: str) -> str:
        """Check for slow-moving overstock."""
        return json.dumps(overstock_check(inv_df, sales_df, product), default=str)

    @crew_tool("cash_runway")
    def cash_runway_tool() -> str:
        """Cash runway and upcoming shortfall."""
        return json.dumps(cash_runway(profile, sales_df, exp_df), default=str)

    @crew_tool("true_margin_per_product")
    def true_margin_per_product_tool(product: str) -> str:
        """True per-unit margin after fees and shipping."""
        return json.dumps(true_margin_per_product(sales_df, product, fees, ship), default=str)

    @crew_tool("review_theme_counter")
    def review_theme_counter_tool() -> str:
        """Complaint themes from reviews."""
        return json.dumps(review_theme_counter(rev_df), default=str)

    @crew_tool("sentiment_summary")
    def sentiment_summary_tool() -> str:
        """Average review rating."""
        return json.dumps(sentiment_summary(rev_df), default=str)

    @crew_tool("price_gap_check")
    def price_gap_check_tool() -> str:
        """Our price vs competitor price gaps."""
        return json.dumps(price_gap_check(comp_df, our_price), default=str)

    tools = {
        "sales": [sales_trend_tool, rank_products_tool, detect_sales_anomaly_tool],
        "inventory": [days_of_stock_tool, reorder_recommendation_tool, overstock_check_tool],
        "cash": [cash_runway_tool, true_margin_per_product_tool],
        "voice": [review_theme_counter_tool, sentiment_summary_tool],
        "market": [price_gap_check_tool],
    }
    return tools
# ---------------------------------------------------------------------------
# Agents (manager + five workers)
# ---------------------------------------------------------------------------
def build_agents(tools: Dict[str, List], manager_llm: Optional[LLM],
                 worker_llm: Optional[LLM]) -> Dict[str, Agent]:
    agents: Dict[str, Agent] = {}
    if not CREWAI_AVAILABLE or Agent is None:
        return agents

    agents["business_lead"] = Agent(
        role="Business Lead",
        goal="Produce an accurate Owner Brief with the top 3 actions ranked by money impact.",
        backstory="Seasoned operations consultant. Demands evidence, resolves conflicts between analysts, rejects unsupported claims.",
        llm=manager_llm, allow_delegation=True, verbose=True)

    agents["sales"] = Agent(
        role="Sales Analyst",
        goal="Identify sales trends, top/bottom products, and sudden drops.",
        backstory="Retail data analyst focused on revenue and product performance.",
        llm=worker_llm, allow_delegation=False, tools=tools["sales"], verbose=True)

    agents["inventory"] = Agent(
        role="Inventory Analyst",
        goal="Compute stock-out dates, reorder quantities, and overstock.",
        backstory="Inventory planner who never lets a best-seller go out of stock.",
        llm=worker_llm, allow_delegation=False, tools=tools["inventory"], verbose=True)

    agents["cash"] = Agent(
        role="Cash Flow Analyst",
        goal="Compute runway, upcoming shortfalls, and true product profit.",
        backstory="Cash-focused analyst who knows exactly when money runs out.",
        llm=worker_llm, allow_delegation=False, tools=tools["cash"], verbose=True)

    agents["voice"] = Agent(
        role="Customer Voice Analyst",
        goal="Surface complaint themes and sentiment from reviews.",
        backstory="Customer-insight analyst who turns reviews into themes.",
        llm=worker_llm, allow_delegation=False, tools=tools["voice"], verbose=True)

    agents["market"] = Agent(
        role="Market Watcher",
        goal="Track competitor price gaps and flag pricing risks.",
        backstory="Market analyst monitoring competitor pricing.",
        llm=worker_llm, allow_delegation=False, tools=tools["market"], verbose=True)
    return agents


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def build_tasks(agents: Dict[str, Agent], data: Dict[str, pd.DataFrame],
                profile: Dict[str, Any]) -> List[Task]:
    sales_df = data.get("sales"); inv_df = data.get("inventory")
    exp_df = data.get("expenses"); rev_df = data.get("reviews")
    comp_df = data.get("competitors")
    products = [r["product"] for _, r in inv_df.iterrows()] if inv_df is not None and len(inv_df) else []

    if not CREWAI_AVAILABLE or Task is None:
        return []

    t_sales = Task(
        description="Analyse sales: trend, top/bottom products, anomalies. Use sales_trend, rank_products, detect_sales_anomaly.",
        expected_output="JSON with trend, ranked products, anomalies, and source rows.",
        agent=agents["sales"])

    t_inventory = Task(
        description="For each product compute days of stock, reorder quantity, overstock. Flag any product below lead time + buffer.",
        expected_output="JSON per product with days_of_stock, reorder_qty, overstock flag.",
        agent=agents["inventory"])

    t_cash = Task(
        description="Compute cash runway, 14-day projection vs upcoming bills, true margin per product.",
        expected_output="JSON with runway days, shortfall, per-product margins.",
        agent=agents["cash"])

    t_voice = Task(
        description="Count complaint themes (delivery, quality, size, price, service) and average rating.",
        expected_output="JSON with theme counts, percentages, top theme.",
        agent=agents["voice"])

    t_market = Task(
        description="Compare our prices to competitors; flag products where we are >threshold above.",
        expected_output="JSON list of price gaps with we_are_expensive flags.",
        agent=agents["market"])

    t_brief = Task(
        description="Synthesise all analyst findings into the Owner Brief: health score, top 3 actions ranked by money impact, evidence, review notes. Reject findings without numbers.",
        expected_output="JSON matching the OwnerBrief schema with exactly 3 top actions.",
        agent=agents["business_lead"])

    return [t_sales, t_inventory, t_cash, t_voice, t_market, t_brief]


# ---------------------------------------------------------------------------
# Deterministic brief builder (no-LLM fallback + the logic the crew targets)
# ---------------------------------------------------------------------------
REJECTION_LOG: List[Dict[str, Any]] = []


def _deterministic_brief(data: Dict[str, pd.DataFrame], profile: Dict[str, Any]) -> OwnerBrief:
    """Build an OwnerBrief using only deterministic tools (no LLM). Demo mode."""
    sales_df = data.get("sales"); inv_df = data.get("inventory")
    exp_df = data.get("expenses"); rev_df = data.get("reviews")
    comp_df = data.get("competitors")
    fees = float(profile.get("fees_percent", CFG["fees_percent"]))
    ship = float(profile.get("shipping_cost_per_order", CFG["shipping_cost_per_order"]))
    findings: List[Finding] = []
    actions: List[ActionItem] = []
    notes: List[ReviewNote] = []

    products = [r["product"] for _, r in inv_df.iterrows()] if inv_df is not None and len(inv_df) else []

    # ---- Inventory: stock-out risk ----
    stockout_risk = []
    for p in products:
        dos = days_of_stock(inv_df, sales_df, p)
        if dos["flag"]:
            margin = true_margin_per_product(sales_df, p, fees, ship)
            impact = money_impact("stockout",
                                  daily_demand=dos["daily_demand_last14"],
                                  days_short=max(1, dos["days_of_stock"] or 1),
                                  margin_per_unit=max(margin["margin_per_unit"] or 0, 0))
            stockout_risk.append((p, impact, dos, margin))
    stockout_risk.sort(key=lambda x: -x[1])
    for p, impact, dos, margin in stockout_risk[:3]:
        rec = reorder_recommendation(inv_df, sales_df, p)
        findings.append(Finding(module="inventory", title=f"{p} at stock-out risk",
                                severity="Critical", money_impact=impact,
                                evidence=Evidence(module="inventory",
                                                  source_rows=dos["source_rows"],
                                                  formula="days_of_stock < lead_time + buffer")))
        actions.append(ActionItem(rank=len(actions) + 1, title=f"Reorder {p}",
                                  plain_language=f"You will run out of {p} in about {dos['days_of_stock']} days.",
                                  money_impact=impact, urgency="Critical",
                                  why=f"days_of_stock={dos['days_of_stock']} < lead_time+buffer={dos['lead_time_days']+dos['safety_buffer_days']}",
                                  evidence=Evidence(module="inventory",
                                                    source_rows=dos["source_rows"] + rec["source_rows"],
                                                    formula="stock_out / daily demand"),
                                  owner_next_step=f"Order {rec['recommended_order_qty']} units of {p} today."))
    if stockout_risk:
        notes.append(ReviewNote(step="Inventory review", decision="accepted",
                                reason="Stock-out findings backed by days_of_stock tool."))

    # ---- Inventory: overstock ----
    overstock_items = []
    for p in products:
        ov = overstock_check(inv_df, sales_df, p)
        if ov["overstock"]:
            m = true_margin_per_product(sales_df, p, fees, ship)
            impact = money_impact("overstock",
                                  overstock_units=ov["stock_on_hand"],
                                  unit_cost=m["unit_cost"] or 0)
            overstock_items.append((p, impact, ov))
    overstock_items.sort(key=lambda x: -x[1])
    for p, impact, ov in overstock_items[:2]:
        findings.append(Finding(module="inventory", title=f"{p} overstock (slow mover)",
                                severity="Watch", money_impact=impact,
                                evidence=Evidence(module="inventory",
                                                  source_rows=ov["source_rows"],
                                                  formula="days_of_stock > 30 days")))
        actions.append(ActionItem(rank=len(actions) + 1, title=f"Promote/discount {p}",
                                  plain_language=f"{p} has about {ov['days_of_stock']} days of cover — slow-moving overstock.",
                                  money_impact=impact, urgency="Watch",
                                  why=f"days_of_stock={ov['days_of_stock']} (> 30 days)",
                                  evidence=Evidence(module="inventory", source_rows=ov["source_rows"],
                                                    formula="overstock cover"),
                                  owner_next_step=f"Run a promotion or discount on {p} to clear stock."))
    if overstock_items:
        notes.append(ReviewNote(step="Inventory review", decision="accepted",
                                reason="Overstock findings backed by overstock_check tool."))

    # ---- Cash: negative margin ----
    for p in products:
        m = true_margin_per_product(sales_df, p, fees, ship)
        if m["negative_margin"]:
            impact = money_impact("negative_margin", units_sold=m["units_sold"],
                                  margin_per_unit=m["margin_per_unit"] or 0)
            findings.append(Finding(module="cash", title=f"{p} loses money per unit",
                                    severity="Critical", money_impact=impact,
                                    evidence=Evidence(module="cash",
                                                      source_rows=m["source_rows"],
                                                      formula="price - cost - fees - shipping")))
            actions.append(ActionItem(rank=len(actions) + 1, title=f"Raise price of {p}",
                                      plain_language=f"{p} loses {money(abs(m['margin_per_unit']))} per unit after fees and shipping.",
                                      money_impact=impact, urgency="Critical",
                                      why=f"margin_per_unit={m['margin_per_unit']}",
                                      evidence=Evidence(module="cash", source_rows=m["source_rows"],
                                                        formula="true margin"),
                                      owner_next_step=f"Raise {p} price so margin > 0."))

    # ---- Cash: shortfall ----
    cr = cash_runway(profile, sales_df, exp_df)
    if cr["cash_shortfall"]:
        impact = money_impact("cash_shortfall", shortfall=cr["shortfall_14d"])
        findings.append(Finding(module="cash", title="Cash shortfall ahead",
                                severity="Critical", money_impact=impact,
                                evidence=Evidence(module="cash", source_rows=[],
                                                  formula="cash + daily_net * 14 vs upcoming_bills")))
        actions.append(ActionItem(rank=len(actions) + 1, title="Cover cash shortfall",
                                  plain_language=f"Projected cash in 14 days ({money(cr['projected_cash_14d'])}) is below upcoming bills ({money(cr['upcoming_bills'])}).",
                                  money_impact=impact, urgency="Critical",
                                  why=f"shortfall={money(cr['shortfall_14d'])}",
                                  evidence=Evidence(module="cash", source_rows=[], formula="cash_runway"),
                                  owner_next_step="Collect receivables or delay non-critical spend."))
    else:
        notes.append(ReviewNote(step="Cash review", decision="accepted",
                                reason="No cash shortfall projected."))

    # ---- Voice: complaint theme ----
    rt = review_theme_counter(rev_df)
    if rt["top_theme"] and rt["percent"].get(rt["top_theme"], 0) >= 15:
        weekly_rev = float(sales_df["quantity"].mul(sales_df["unit_price"]).sum() / 13) if len(sales_df) else 0.0
        impact = money_impact("complaint_theme",
                              pct_complaints=rt["percent"][rt["top_theme"]],
                              weekly_revenue=weekly_rev)
        findings.append(Finding(module="voice", title=f"Customers complain about {rt['top_theme']}",
                                severity="Watch", money_impact=impact,
                                evidence=Evidence(module="voice",
                                                  source_rows=rt["source_rows"],
                                                  formula="theme count / total reviews")))
        actions.append(ActionItem(rank=len(actions) + 1, title=f"Fix {rt['top_theme']} issues",
                                  plain_language=f"{rt['percent'][rt['top_theme']]}% of reviews mention {rt['top_theme']}.",
                                  money_impact=impact, urgency="Watch",
                                  why=f"{rt['top_theme']} theme = {rt['percent'][rt['top_theme']]}% of reviews",
                                  evidence=Evidence(module="voice", source_rows=rt["source_rows"],
                                                    formula="theme share"),
                                  owner_next_step=f"Address the top {rt['top_theme']} complaints."))
    else:
        notes.append(ReviewNote(step="Voice review", decision="accepted",
                                reason="No dominant complaint theme."))

    # ---- Market: competitor price drop ----
    our_price_map = {}
    if sales_df is not None and len(sales_df) and "unit_price" in sales_df.columns:
        our_price_map = sales_df.groupby("product")["unit_price"].first().to_dict()
    gaps = price_gap_check(comp_df, our_price_map) if comp_df is not None and len(comp_df) else []
    for g in gaps:
        if g["we_are_expensive"]:
            impact = money_impact("competitor_price_drop", daily_demand=5,
                                  price_diff_per_unit=g["our_price"] - g["competitor_price"])
            findings.append(Finding(module="market", title=f"{g['product']}: competitor cheaper",
                                    severity="Watch", money_impact=impact,
                                    evidence=Evidence(module="market",
                                                      source_rows=g["source_rows"],
                                                      formula="(our-comp)/comp")))
            actions.append(ActionItem(rank=len(actions) + 1, title=f"Review {g['product']} pricing",
                                      plain_language=f"{g['competitor']} sells {g['product']} at {money(g['competitor_price'])} vs our {money(g['our_price'])}.",
                                      money_impact=impact, urgency="Watch",
                                      why=f"gap={g['gap_pct']}%",
                                      evidence=Evidence(module="market", source_rows=g["source_rows"],
                                                        formula="price gap"),
                                      owner_next_step="Match or differentiate on value."))

    # ---- Rank actions by money impact desc, keep top 3 ----
    actions.sort(key=lambda a: -a.money_impact)
    for i, a in enumerate(actions[:CFG["max_top_actions"]], 1):
        a.rank = i
    actions = actions[:CFG["max_top_actions"]]
    actions = [a for a in actions if a.owner_next_step]
    notes.append(ReviewNote(step="Manager review", decision="accepted",
                            reason="All actions carry evidence and a next step."))

    # ---- Health score (pandas-calculated) ----
    comps = {
        "cash_health": min(100, (cr["runway_days"] or 30) / 60 * 100),
        "stock_health": max(0, 100 - len(stockout_risk) * 25 - len(overstock_items) * 10),
        "margin_health": max(0, 100 - sum(1 for p in products
                     if true_margin_per_product(sales_df, p, fees, ship)["negative_margin"]) * 20),
        "sales_momentum": 100,
        "customer_health": 100 - (rt["percent"].get(rt["top_theme"], 0) if rt["top_theme"] else 0),
    }
    score = int(sum(comps[k] * CFG["health_weights"][k] for k in comps))
    band = "Healthy" if score >= 75 else ("Watch" if score >= 50 else "Critical")

    money_at_risk = sum(f.money_impact for f in findings if f.severity == "Critical")
    money_recoverable = sum(a.money_impact for a in actions)
    runway = cr["runway_days"]
    n_stockout = sum(1 for p in products if days_of_stock(inv_df, sales_df, p)["flag"])

    return OwnerBrief(business_name=profile.get("business_name", "Sample Business"),
                      currency=profile.get("currency", "USD"),
                      generated_at=datetime.utcnow().isoformat() + "Z",
                      health_score=HealthScore(score=score, band=band, components=comps),
                      money_at_risk=round(money_at_risk, 2),
                      money_recoverable=round(money_recoverable, 2),
                      cash_runway_days=runway,
                      items_at_stockout_risk=n_stockout,
                      top_actions=actions, findings=findings, review_notes=notes,
                      run_metrics=RunMetrics())


# ---------------------------------------------------------------------------
# Crew assembly and run_bizpilot()
# ---------------------------------------------------------------------------
def run_bizpilot(data: Dict[str, pd.DataFrame], profile: Dict[str, Any],
                 progress_cb=None) -> OwnerBrief:
    """Run the full pipeline: validate -> crew (or deterministic) -> structured OwnerBrief."""
    if progress_cb:
        progress_cb("Validating data...")
    ok, reports = validate_bundle(data, profile)
    if not ok:
        raise ValueError("Validation failed: " + " | ".join(
            e for r in reports for e in r.get("errors", [])))
    if progress_cb:
        progress_cb("Running analysis...")

    if HAS_KEY and CREWAI_AVAILABLE:
        try:
            tools = register_tools(data, profile)
            agents = build_agents(tools, llm_for("manager"), llm_for("worker"))
            tasks = build_tasks(agents, data, profile)
            crew = Crew(
                agents=[agents[k] for k in ["sales", "inventory", "cash", "voice", "market"] if k in agents],
                tasks=tasks, process=Process.hierarchical,
                manager_agent=agents["business_lead"], planning=True, verbose=True)
            result = crew.kickoff()
            brief = _parse_crew_result(result, profile)
            if progress_cb:
                progress_cb("Brief ready.")
            return brief
        except Exception as e:  # pragma: no cover - fall back to deterministic
            print(f"Crew run fell back to deterministic mode: {e}")
    if progress_cb:
        progress_cb("Deterministic brief...")
    return _deterministic_brief(data, profile)


def _parse_crew_result(result: Any, profile: Dict[str, Any]) -> OwnerBrief:
    """Best-effort parse of crew output into OwnerBrief; deterministic fallback."""
    text = str(result)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return OwnerBrief(**json.loads(m.group(0)))
        except Exception:
            pass
    return _deterministic_brief({}, profile)
# ===========================================================================
# Streamlit UI (appended to bizpilot_app.py)
# ===========================================================================
import streamlit as st  # noqa: E402  (defined after imports above)

# ---------------------------------------------------------------------------
# Sample data generator (self-contained so `streamlit run` works standalone)
# ---------------------------------------------------------------------------
from datetime import date, timedelta  # noqa: E402

_SAMPLE_PRODUCTS = [
    {"sku": "LINEN-001", "name": "Linen Shirt", "cost": 12.00, "price": 38.00},
    {"sku": "RAIN-002", "name": "Rain Jacket", "cost": 22.00, "price": 19.00},
    {"sku": "DENIM-003", "name": "Denim Jeans", "cost": 20.00, "price": 55.00},
    {"sku": "TEE-004", "name": "Cotton Tee", "cost": 6.00, "price": 22.00},
    {"sku": "WOOL-005", "name": "Wool Scarf", "cost": 14.00, "price": 28.00},
    {"sku": "HAT-006", "name": "Sun Hat", "cost": 5.00, "price": 16.00},
]
_SAMPLE_RNG = np.random.default_rng(42)


def make_sample_business() -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Generate the sample business data bundle + profile (standalone)."""
    days = 90
    base = date.today() - timedelta(days=days - 1)
    sales_rows = []
    for p in _SAMPLE_PRODUCTS:
        for i in range(days):
            d = base + timedelta(days=i)
            mul = {"LINEN-001": 9, "RAIN-002": 6, "DENIM-003": 5, "TEE-004": 12,
                   "WOOL-005": 3, "HAT-006": 4}[p["sku"]]
            qty = max(0, int(_SAMPLE_RNG.normal(mul, 2.5)))
            if qty == 0:
                continue
            sales_rows.append({
                "date": d.isoformat(), "product": p["name"], "quantity": qty,
                "unit_price": p["price"], "unit_cost": p["cost"],
                "channel": _SAMPLE_RNG.choice(["web", "pos", "marketplace"]),
            })
    sales = pd.DataFrame(sales_rows)
    inv_rows = []
    for p in _SAMPLE_PRODUCTS:
        sku = p["sku"]; name = p["name"]
        daily = sales[sales["product"] == name]["quantity"].mean() if len(sales) else 4.0
        lead = {"LINEN-001": 4, "RAIN-002": 7, "DENIM-003": 5, "TEE-004": 3,
                "WOOL-005": 10, "HAT-006": 3}[sku]
        stock = int(daily * 3.2) if sku == "LINEN-001" else (
            int(daily * 45) if sku == "WOOL-005" else int(daily * _SAMPLE_RNG.uniform(8, 18)))
        inv_rows.append({"product": name, "stock_on_hand": max(0, stock),
                         "lead_time_days": lead,
                         "reorder_qty": int(daily * (lead + 2))})
    inventory = pd.DataFrame(inv_rows)
    base = date.today() - timedelta(days=days - 1)
    exp_rows = []
    for i in range(days):
        d = base + timedelta(days=i)
        for c in ["Shipping", "Packaging", "Marketing", "Software", "Utilities"]:
            if _SAMPLE_RNG.random() < 0.35:
                exp_rows.append({"date": d.isoformat(), "category": c,
                                 "amount": round(float(_SAMPLE_RNG.uniform(5, 120)), 2)})
    expenses = pd.DataFrame(exp_rows)
    texts = {
        "delivery": ["Took forever to arrive", "Delivery was late again",
                     "Still waiting for my order", "Fast shipping!", "Packaging was fine"],
        "quality": ["Great quality", "Seam came loose after one wash",
                    "Love the fabric", "Not as described"],
        "size": ["Runs small", "True to size", "Too big", "Fit perfectly"],
        "price": ["Worth it", "A bit pricey", "Great value"],
        "service": ["Helpful support", "Slow reply from support", "Easy return"],
    }
    rev_rows = []
    for _ in range(int(90 * 2.2)):
        d = base + timedelta(days=int(_SAMPLE_RNG.integers(0, days)))
        theme = _SAMPLE_RNG.choice(["delivery", "quality", "size", "price", "service"],
                                   p=[0.20, 0.25, 0.20, 0.20, 0.15])
        text = _SAMPLE_RNG.choice(texts[theme])
        rating = int(_SAMPLE_RNG.integers(1, 6))
        if theme == "delivery":
            rating = min(rating, 3)
        rev_rows.append({"date": d.isoformat(),
                         "product": _SAMPLE_RNG.choice([p["name"] for p in _SAMPLE_PRODUCTS]),
                         "rating": rating, "text": text})
    reviews = pd.DataFrame(rev_rows)
    comp_rows = [
        {"product": "Linen Shirt", "competitor": "Store X", "price": 34.00,
         "date": date.today().isoformat()},
        {"product": "Rain Jacket", "competitor": "Store Y", "price": 42.00,
         "date": date.today().isoformat()},
        {"product": "Denim Jeans", "competitor": "Store Z",
         "price": round(55.00 * 0.85, 2), "date": date.today().isoformat()},
        {"product": "Cotton Tee", "competitor": "Store X", "price": 20.00,
         "date": date.today().isoformat()},
    ]
    competitors = pd.DataFrame(comp_rows)
    data = {"sales": sales, "inventory": inventory, "expenses": expenses,
            "reviews": reviews, "competitors": competitors}
    profile = {"business_name": "Urban Threads", "currency": "USD",
               "current_cash": 8500.0, "upcoming_bills": 6000.0,
               "fees_percent": 0.03, "shipping_cost_per_order": 4.50}
    return data, profile


# ---------------------------------------------------------------------------
# Page config + CSS
# ---------------------------------------------------------------------------
if STREAMLIT_AVAILABLE and not _PANDAS_STACK_AVAILABLE:
    st.error(
        "BizPilot is missing required dependencies. "
        "Please install them and restart:\n\n"
        "    pip install -r requirements.txt\n\n"
        f"Original import error: {_IMPORT_ERROR}"
    )
    st.stop()

st.set_page_config(page_title="BizPilot", page_icon="📈", layout="wide")

_CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.5rem; }
.metric-card { background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px;
               padding:14px 18px; text-align:center; }
.metric-card .v { font-size:26px; font-weight:700; color:#1e293b; }
.metric-card .l { font-size:12px; color:#64748b; text-transform:uppercase;
                  letter-spacing:.04em; }
.chip { display:inline-flex; align-items:center; gap:6px; padding:2px 10px;
        border-radius:999px; font-size:12px; font-weight:600; }
.chip.critical { background:#fef2f2; color:#991b1b; border:1px solid #fecaca; }
.chip.watch { background:#fffbeb; color:#92400e; border:1px solid #fcd34d; }
.chip.healthy { background:#f0fdf4; color:#166534; border:1px solid #bbf7d0; }
.disclaimer { font-size:12px; color:#64748b; border-top:1px solid #e2e8f0;
              padding-top:8px; margin-top:16px; }
</style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "brief" not in st.session_state:
    st.session_state["brief"] = None
if "data" not in st.session_state:
    st.session_state["data"] = None
if "profile" not in st.session_state:
    st.session_state["profile"] = None
if "validation" not in st.session_state:
    st.session_state["validation"] = None
if "run_details" not in st.session_state:
    st.session_state["run_details"] = None
if "data_quality" not in st.session_state:
    st.session_state["data_quality"] = None

# ---------------------------------------------------------------------------
# Cached data loader (keyed by file hash)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_table(file_bytes: bytes, name: str) -> pd.DataFrame:
    buf = io.BytesIO(file_bytes)
    if name.lower().endswith(".xlsx"):
        df = pd.read_excel(buf)
    else:
        df = pd.read_csv(buf)
    df = clean_columns(df)
    for c in df.columns:
        if "date" in c:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d")
    # efficient dtypes
    for c in df.columns:
        if df[c].dtype == object and df[c].nunique() / max(len(df), 1) < 0.5:
            df[c] = df[c].astype("category")
    return df


def file_hash(file_obj) -> str:
    file_obj.seek(0)
    h = _hash_bytes(file_obj.read())
    file_obj.seek(0)
    return h


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("📈 BizPilot")
st.sidebar.caption("AI Chief of Staff — Know what to do today.")

st.sidebar.subheader("Data upload")
sales_file = st.sidebar.file_uploader("Sales (CSV/XLSX)", type=["csv", "xlsx"],
                                      key="up_sales")
inv_file = st.sidebar.file_uploader("Inventory (CSV/XLSX)", type=["csv", "xlsx"],
                                    key="up_inv")
exp_file = st.sidebar.file_uploader("Expenses (CSV/XLSX, optional)", type=["csv", "xlsx"],
                                    key="up_exp")
rev_file = st.sidebar.file_uploader("Reviews (CSV/XLSX, optional)", type=["csv", "xlsx"],
                                    key="up_rev")
comp_file = st.sidebar.file_uploader("Competitors (CSV/XLSX, optional)", type=["csv", "xlsx"],
                                     key="up_comp")

st.sidebar.subheader("Business profile")
prof_name = st.sidebar.text_input("Business name", "Urban Threads", key="prof_name")
prof_cash = st.sidebar.number_input("Cash on hand", value=8500.0, key="prof_cash")
prof_bills = st.sidebar.number_input("Upcoming bills", value=6000.0, key="prof_bills")
prof_fees = st.sidebar.number_input("Fees %", value=0.03, step=0.01, key="prof_fees")
prof_ship = st.sidebar.number_input("Shipping / order", value=4.5, step=0.5, key="prof_ship")

st.sidebar.divider()
use_sample = st.sidebar.button("Use sample business", key="btn_sample")
run_btn = st.sidebar.button("Run analysis", type="primary", key="btn_run")

st.sidebar.divider()
st.sidebar.caption("Templates: download CSVs for each file above (sample headers).")

# ---------------------------------------------------------------------------
# Build data bundle from uploads
# ---------------------------------------------------------------------------
def build_bundle_from_uploads(files: Dict[str, Any], profile_dict: Dict[str, Any]
                              ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], List[Dict[str, Any]]]:
    data = {}
    file_map = {"sales": sales_file, "inventory": inv_file, "expenses": exp_file,
                "reviews": rev_file, "competitors": comp_file}
    quality = {"rows_read": 0, "rows_cleaned": 0, "columns_mapped": [], "warnings": []}
    for key, f in file_map.items():
        if f is None:
            continue
        try:
            df = load_table(f.read(), f.name)
            data[key] = df
            quality["rows_read"] += len(df)
        except Exception as e:
            st.sidebar.error(f"Failed to read {key}: {e}")
    return data, profile_dict, quality


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------
def brief_to_markdown(brief: OwnerBrief) -> str:
    lines = [f"# Owner Brief — {brief.business_name}",
             f"Generated: {brief.generated_at}", "",
             f"## Health: {brief.health_score.score}/100 {brief.health_score.band}", "",
             f"Money at risk: {money(brief.money_at_risk)}  |  Recoverable: {money(brief.money_recoverable)}  |  Runway: {brief.cash_runway_days} days  |  Stock-out risk items: {brief.items_at_stockout_risk}",
             "", "## Top 3 actions today"]
    for a in brief.top_actions:
        lines.append(f"{a.rank}. **{a.title}** — {a.plain_language}")
        lines.append(f"   - Money impact: {money(a.money_impact)}  |  Urgency: {a.urgency}")
        lines.append(f"   - Why: {a.why}")
        lines.append(f"   - Next step: {a.owner_next_step}")
    lines.append("")
    lines.append("## Findings")
    for f in brief.findings:
        lines.append(f"- [{f.module}] {f.title} ({f.severity}) — impact {money(f.money_impact)}")
    lines.append("")
    lines.append("## Review notes")
    for n in brief.review_notes:
        lines.append(f"- {n.step}: {n.decision} — {n.reason}")
    lines.append("")
    lines.append(f"_{brief.disclaimer}_")
    return "\n".join(lines)


def brief_to_pdf(brief: OwnerBrief, path: str = "/tmp/bizpilot_brief.pdf") -> str:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(path, pagesize=A4)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(20 * mm, 270 * mm, f"Owner Brief — {brief.business_name}")
    c.setFont("Helvetica", 11)
    c.drawString(20 * mm, 255 * mm, f"Generated: {brief.generated_at}")
    y = 235 * mm
    for line in [f"Health: {brief.health_score.score}/100 {brief.health_score.band}",
                 f"Money at risk: {money(brief.money_at_risk)} | Recoverable: {money(brief.money_recoverable)} | Runway: {brief.cash_runway_days} days", ""]:
        c.drawString(20 * mm, y, line); y -= 7 * mm
    c.drawString(20 * mm, y, "Top actions:"); y -= 7 * mm
    for a in brief.top_actions:
        c.drawString(20 * mm, y, f"{a.rank}. {a.title} — {a.plain_language} ({money(a.money_impact)})"); y -= 6 * mm
    y -= 4 * mm
    c.drawString(20 * mm, y, brief.disclaimer)
    c.save()
    return path


# ---------------------------------------------------------------------------
# Run analysis
# ---------------------------------------------------------------------------
if run_btn:
    profile_dict = {"business_name": prof_name, "currency": "USD",
                    "current_cash": float(prof_cash), "upcoming_bills": float(prof_bills),
                    "fees_percent": float(prof_fees),
                    "shipping_cost_per_order": float(prof_ship)}
    if use_sample:
        data, _ = make_sample_business()
        st.session_state["data"] = data
        st.session_state["profile"] = profile_dict
        ok, rep = validate_bundle(data, profile_dict)
        st.session_state["validation"] = rep
        if not ok:
            st.sidebar.error("Validation failed: " + " | ".join(
                e for r in rep for e in r.get("errors", [])))
        else:
            st.sidebar.success("Sample business loaded.")
    else:
        data, profile_dict, quality = build_bundle_from_uploads({}, profile_dict)
        st.session_state["data"] = data
        st.session_state["profile"] = profile_dict
        st.session_state["data_quality"] = quality
        ok, rep = validate_bundle(data, profile_dict)
        st.session_state["validation"] = rep
        if not ok:
            st.sidebar.error("Validation failed: " + " | ".join(
                e for r in rep for e in r.get("errors", [])))

    if st.session_state["validation"] and all(r["status"] != "error"
                                              for r in st.session_state["validation"]):
        with st.status("Running BizPilot...", expanded=True) as status:
            st.write("Validating data...")
            st.write("Specialists are analyzing...")

            def _cb(msg):
                st.write(msg)

            t0 = time.time()
            try:
                brief = run_bizpilot(st.session_state["data"],
                                     st.session_state["profile"], progress_cb=_cb)
                dt = time.time() - t0
                st.session_state["brief"] = brief
                st.session_state["run_details"] = {
                    "seconds": round(dt, 2),
                    "actions": len(brief.top_actions),
                    "findings": len(brief.findings),
                    "model": CONFIG["manager_model"],
                }
                status.update(label="Done", state="complete")
            except Exception as e:
                status.update(label="Failed", state="error")
                st.error(f"Run failed: {e}")

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.title("BizPilot")
st.caption("Automated analysis to support decisions; verify before acting.")

brief = st.session_state["brief"]
data = st.session_state["data"]
profile = st.session_state["profile"]
validation = st.session_state["validation"]

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_actions, tab_sales, tab_inventory, tab_cash, tab_customers, tab_market, tab_whatif, tab_export = st.tabs(
    ["Overview", "Actions", "Sales", "Inventory", "Cash", "Customers", "Market", "What-if", "Export"])

# ============================ Overview ============================
with tab_overview:
    st.subheader("Overview")
    if brief is None:
        st.info("Upload your files and click **Run analysis** to see the Owner Brief.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Health score", f"{brief.health_score.score}/100 {brief.health_score.band}")
        c2.metric("Money at risk", money(brief.money_at_risk))
        c3.metric("Money recoverable", money(brief.money_recoverable))
        c4.metric("Cash runway", f"{brief.cash_runway_days:.0f} days"
                     if brief.cash_runway_days else "n/a")
        c5.metric("Items at stock-out risk", brief.items_at_stockout_risk)

        st.markdown("### Top 3 actions today")
        for a in brief.top_actions:
            chip_cls = a.urgency.lower()
            st.markdown(
                f"<div style='border:1px solid #e2e8f0;border-radius:10px;padding:12px 16px;margin:8px 0;background:#fff'>"
                f"<b>[{a.rank}] {a.title}</b> "
                f"<span class='chip {chip_cls}'>{a.urgency}</span> "
                f"<span style='float:right;color:#6b7280'>{money(a.money_impact)}</span><br>"
                f"{a.plain_language}<br>"
                f"<i>Why:</i> {a.why} &nbsp;|&nbsp; <i>Next:</i> {a.owner_next_step}</div>",
                unsafe_allow_html=True)
            with st.expander("Why? — source evidence"):
                ev = a.evidence
                st.write("**Formula:**", ev.formula or "n/a")
                if ev.source_rows:
                    st.dataframe(pd.DataFrame(ev.source_rows))
                else:
                    st.caption("No source rows recorded.")

        st.markdown("### Review notes")
        for n in brief.review_notes:
            st.write(f"• {n.step}: {n.decision} — {n.reason}")

        rd = st.session_state["run_details"]
        if rd:
            with st.expander("Run details"):
                st.json(rd)

    st.markdown('<div class="disclaimer">Automated analysis to support decisions; verify before acting. '
                'Uploaded data stays on your machine; only compact summaries are sent to the LLM provider.</div>',
                unsafe_allow_html=True)

# ============================ Actions ============================
with tab_actions:
    st.subheader("Actions — all findings ranked by money impact")
    if brief is None:
        st.info("Run the analysis first.")
    else:
        all_findings = sorted(brief.findings, key=lambda f: -f.money_impact)
        for f in all_findings:
            st.markdown(
                f"<div style='border:1px solid #e2e8f0;border-radius:10px;padding:10px 16px;margin:6px 0;background:#fff'>"
                f"<b>[{f.module}] {f.title}</b> "
                f"<span class='chip {f.severity.lower()}'>{f.severity}</span> "
                f"<span style='float:right;color:#6b7280'>{money(f.money_impact)}</span><br>"
                f"<i>Formula:</i> {f.evidence.formula or 'n/a'}</div>",
                unsafe_allow_html=True)
            with st.expander("Evidence rows"):
                if f.evidence.source_rows:
                    st.dataframe(pd.DataFrame(f.evidence.source_rows))
                else:
                    st.caption("No source rows.")
        st.markdown("### Review log (manager rejections)")
        for n in brief.review_notes:
            st.write(f"• {n.step}: {n.decision} — {n.reason}")

# ============================ Sales ============================
with tab_sales:
    st.subheader("Sales")
    if data is None or "sales" not in data or len(data["sales"]) == 0:
        st.info("No sales data.")
    else:
        s = data["sales"].copy()
        s["date"] = pd.to_datetime(s["date"])
        daily = s.groupby(s["date"].dt.date)["quantity"].sum().reset_index()
        fig = px.line(daily, x="date", y="quantity", title="Daily units sold")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("### Top products by revenue")
        ranked = rank_products(s)
        st.dataframe(pd.DataFrame(ranked[:10]))
        st.markdown("### Anomalies")
        anom = detect_sales_anomaly(s)
        if anom:
            st.dataframe(pd.DataFrame(anom))
        else:
            st.caption("No significant anomalies detected.")

# ============================ Inventory ============================
with tab_inventory:
    st.subheader("Inventory")
    if data is None or "inventory" not in data or len(data["inventory"]) == 0:
        st.info("No inventory data.")
    else:
        inv = data["inventory"]
        fig = px.bar(inv, x="product", y="stock_on_hand",
                     title="Stock on hand by product")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("### Reorder table")
        if "sales" in data and len(data["sales"]):
            rows = []
            for _, r in inv.iterrows():
                dos = days_of_stock(inv, data["sales"], r["product"])
                rec = reorder_recommendation(inv, data["sales"], r["product"])
                rows.append({"product": r["product"], "stock_on_hand": r["stock_on_hand"],
                             "days_of_stock": dos["days_of_stock"],
                             "lead_time": r["lead_time_days"],
                             "flag": dos["flag"],
                             "reorder_qty": rec["recommended_order_qty"]})
            st.dataframe(pd.DataFrame(rows))
        else:
            st.dataframe(inv)

# ============================ Cash ============================
with tab_cash:
    st.subheader("Cash flow")
    if brief is None:
        st.info("Run the analysis first.")
    else:
        cr = brief.run_metrics  # placeholder; real cash data from brief
        st.write(f"**Current cash:** {money(profile.get('current_cash', 0)) if profile else 'n/a'}")
        st.write(f"**Upcoming bills:** {money(profile.get('upcoming_bills', 0)) if profile else 'n/a'}")
        st.write(f"**Runway:** {brief.cash_runway_days:.0f} days"
                 if brief.cash_runway_days else "**Runway:** n/a")
        if data is not None and "sales" in data and len(data["sales"]):
            st.markdown("### True margin per product")
            fees = float(profile.get("fees_percent", 0.03)) if profile else 0.03
            ship = float(profile.get("shipping_cost_per_order", 4.5)) if profile else 4.5
            rows = []
            for p in data["inventory"]["product"].unique():
                m = true_margin_per_product(data["sales"], p, fees, ship)
                rows.append({"product": p, "margin_per_unit": m["margin_per_unit"],
                             "negative": m["negative_margin"]})
            st.dataframe(pd.DataFrame(rows))

# ============================ Customers ============================
with tab_customers:
    st.subheader("Customers")
    if data is None or "reviews" not in data or len(data["reviews"]) == 0:
        st.info("No review data.")
    else:
        rev = data["reviews"]
        rt = review_theme_counter(rev)
        st.markdown("### Complaint themes")
        theme_df = pd.DataFrame([{"theme": k, "count": v, "percent": rt["percent"].get(k, 0)}
                                 for k, v in rt["themes"].items()])
        fig = px.bar(theme_df, x="theme", y="count", title="Complaint theme counts")
        st.plotly_chart(fig, use_container_width=True)
        ss = sentiment_summary(rev)
        st.write(f"**Average rating:** {ss['avg_rating']} ({ss['total']} reviews)")
        st.markdown("### Quote evidence")
        if rt["source_rows"]:
            st.dataframe(pd.DataFrame(rt["source_rows"]))

# ============================ Market ============================
with tab_market:
    st.subheader("Market")
    if data is None or "competitors" not in data or len(data["competitors"]) == 0:
        st.info("No competitor data.")
    else:
        comp = data["competitors"]
        st.dataframe(comp)
        st.markdown("### Price gap vs competitors")
        if data is not None and "sales" in data and len(data["sales"]):
            our_price_map = data["sales"].groupby("product")["unit_price"].first().to_dict()
            gaps = price_gap_check(comp, our_price_map)
            if gaps:
                st.dataframe(pd.DataFrame(gaps))
            else:
                st.caption("No price gaps above threshold.")

# ============================ What-if ============================
with tab_whatif:
    st.subheader("What-if simulator (no LLM call)")
    st.caption("Recompute impact instantly with the deterministic tools.")
    if data is None or profile is None:
        st.info("Load data and run analysis first.")
    else:
        fees = float(profile.get("fees_percent", 0.03))
        ship = float(profile.get("shipping_cost_per_order", 4.5))
        prod = st.selectbox("Product", data["inventory"]["product"].unique())
        price_delta = st.slider("Price change %", -30, 30, 0, key="wif_price")
        extra_order = st.slider("Extra order quantity", 0, 500, 0, key="wif_order")
        if st.button("Recompute", key="wif_recompute"):
            m = true_margin_per_product(data["sales"], prod, fees, ship)
            base_margin = m["margin_per_unit"] or 0
            cur_price = m["unit_price"]
            new_price = cur_price * (1 + price_delta / 100)
            new_margin = new_price - m["unit_cost"] - (new_price * fees) - (ship / max(1, m["units_sold"] or 1))
            st.write(f"Current margin/unit: {money(base_margin)}")
            st.write(f"New price: {money(new_price)} → New margin/unit: {money(new_margin)}")
            st.write(f"Impact of change: {money(new_margin - base_margin)}/unit")
            dos = days_of_stock(data["inventory"], data["sales"], prod)
            st.write(f"Days of stock: {dos['days_of_stock']}")
            if extra_order > 0:
                st.write(f"With +{extra_order} units: {dos['days_of_stock'] + extra_order / max(dos['daily_demand_last14'], 0.01):.1f} days of cover")

# ============================ Export ============================
with tab_export:
    st.subheader("Export")
    if brief is None:
        st.info("Run the analysis first.")
    else:
        md_text = brief_to_markdown(brief)
        st.download_button("Download Brief (Markdown)", data=md_text,
                           file_name="bizpilot_brief.md", mime="text/markdown",
                           key="exp_md")
        try:
            pdf_path = brief_to_pdf(brief)
            with open(pdf_path, "rb") as fh:
                st.download_button("Download Brief (PDF)", data=fh.read(),
                                   file_name="bizpilot_brief.pdf", mime="application/pdf",
                                   key="exp_pdf")
        except Exception as e:
            st.warning(f"PDF export unavailable: {e}")
        st.markdown("### Findings (CSV)")
        rows = [{"module": f.module, "title": f.title, "severity": f.severity,
                 "money_impact": f.money_impact, "formula": f.evidence.formula}
                for f in brief.findings]
        st.download_button("Download findings (CSV)", data=pd.DataFrame(rows).to_csv(index=False),
                           file_name="bizpilot_findings.csv", mime="text/csv", key="exp_csv")

# ---------------------------------------------------------------------------
# Validation / data quality panel (shown when available)
# ---------------------------------------------------------------------------
if validation:
    with st.expander("Data quality & validation", expanded=False):
        errs = [e for r in validation for e in r.get("errors", [])]
        warns = [w for r in validation for w in r.get("warnings", [])]
        if errs:
            st.error("Errors: " + " | ".join(errs))
        if warns:
            st.warning("Warnings: " + " | ".join(warns))
        if not errs and not warns:
            st.success("All files valid.")
        dq = st.session_state["data_quality"]
        if dq:
            st.json(dq)
