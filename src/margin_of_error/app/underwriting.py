"""Interactive Ames underwriting and Streamlit presentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from margin_of_error.app.artifacts import AppArtifacts, ArtifactLoadError, load_app_artifacts
from margin_of_error.config import EconomicsConfig
from margin_of_error.economics.simulation import maximum_allowable_offer, sample_flip_profit
from margin_of_error.economics.underwriter import underwrite
from margin_of_error.features.engineering import ORDINAL_COLS
from margin_of_error.models.baseline import log_predictions_to_dollars


@dataclass(frozen=True)
class ValuationResult:
    """Point value and calibrated interval for one property."""

    point_value: float
    interval_low: float
    interval_high: float
    interval_width: float
    nominal_coverage: float


@dataclass(frozen=True)
class GuidanceRow:
    """One causal-renovation row shown in the app."""

    feature: str
    current_value: str
    estimated_lift: float
    estimated_cost: float
    net_value: float
    payback_ratio: float
    verdict: str


@dataclass(frozen=True)
class UnderwritingVerdict:
    """Complete app-level verdict object used by tests and Streamlit."""

    valuation: ValuationResult
    base_valuation: ValuationResult
    uplift_mode: str
    uplift_amount: float
    verdict: str
    reason: str
    renovation_tier: str
    purchase_price: float
    expected_profit: float
    profit_p10: float
    profit_p90: float
    prob_loss: float
    prob_above_min_margin: float
    profit_draws: np.ndarray
    causal_guidance: list[GuidanceRow]

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly payload, excluding raw draws."""
        payload = asdict(self)
        payload.pop("profit_draws", None)
        return payload


@dataclass(frozen=True)
class GateCheck:
    """One of the three underwriting checks, evaluated for one property.

    ``status`` is ``"pass"`` (meets the approve threshold), ``"borderline"``
    (meets only the refer threshold), or ``"fail"``. The statuses mirror
    ``margin_of_error.economics.underwriter.classify_verdict`` exactly, they
    are computed from the same config thresholds, so the panel the app renders
    can never disagree with the verdict the engine issued.
    """

    name: str
    status: str
    detail: str


TREATMENT_LABELS: dict[str, tuple[str, str]] = {
    "KitchenQual_per_step": ("Kitchen quality", "KitchenQual"),
    "BsmtFinType1_per_step": ("Basement finish", "BsmtFinType1"),
    "HeatingQC_per_step": ("Heating quality", "HeatingQC"),
    "FireplaceQu_per_step": ("Fireplace quality", "FireplaceQu"),
    "GarageFinish_per_step": ("Garage finish", "GarageFinish"),
    "ExterQual_per_step": ("Exterior quality", "ExterQual"),
    "FullBath_per_unit": ("Full bathroom", "FullBath"),
    "HalfBath_per_unit": ("Half bathroom", "HalfBath"),
    "BsmtFullBath_per_unit": ("Basement full bathroom", "BsmtFullBath"),
}


def build_property_frame(
    artifacts: AppArtifacts,
    overrides: dict[str, Any],
) -> pd.DataFrame:
    """Create the one-row model input using saved defaults plus user overrides."""
    row = dict(artifacts.defaults)
    for key, value in overrides.items():
        if key in row and value is not None:
            row[key] = value
    if "YearBuilt" in row and "YearRemodAdd" in row:
        row["YearRemodAdd"] = max(int(row["YearBuilt"]), int(row["YearRemodAdd"]))
    if "GarageCars" in overrides and "GarageArea" in row:
        row["GarageArea"] = max(float(row.get("GarageCars") or 0.0) * 240.0, 0.0)
    if row.get("GarageCars") == 0:
        for column in ("GarageType", "GarageFinish", "GarageQual", "GarageCond", "GarageYrBlt"):
            if column in row:
                row[column] = np.nan
    if row.get("TotalBsmtSF") == 0:
        for column in ("BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"):
            if column in row:
                row[column] = np.nan
        for column in ("BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath"):
            if column in row:
                row[column] = 0
    return pd.DataFrame([{column: row.get(column) for column in artifacts.feature_columns}])


def _score_valuation(artifacts: AppArtifacts, property_frame: pd.DataFrame) -> ValuationResult:
    """Run Phase 1 point model plus Phase 2 CQR interval."""
    point_log = np.asarray(artifacts.point_model.predict(property_frame))
    point_value = float(log_predictions_to_dollars(point_log, artifacts.smearing_factor)[0])
    interval = artifacts.cqr_model.predict(property_frame).to_dollars()
    low = float(interval.y_lower[0])
    high = float(interval.y_upper[0])
    return ValuationResult(
        point_value=point_value,
        interval_low=low,
        interval_high=high,
        interval_width=high - low,
        nominal_coverage=float(interval.nominal_coverage),
    )


def _current_value(property_frame: pd.DataFrame, column: str) -> str:
    if column not in property_frame.columns:
        return "not available"
    value = property_frame.iloc[0][column]
    if pd.isna(value):
        return "none"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def renovation_guidance(
    artifacts: AppArtifacts,
    property_frame: pd.DataFrame,
) -> list[GuidanceRow]:
    """Compare Phase 3 average treatment estimates against configured costs."""
    economics = artifacts.economics
    effects = economics.flip.causal_renovation_uplifts
    costs = economics.renovation.treatment_costs_usd
    rows: list[GuidanceRow] = []
    for treatment_key, effect in effects.items():
        if effect is None or treatment_key not in TREATMENT_LABELS:
            continue
        label, source_column = TREATMENT_LABELS[treatment_key]
        current = _current_value(property_frame, source_column)
        cost = float(costs.get(treatment_key, 0.0))
        lift = float(effect)
        net = lift - cost
        payback = lift / cost if cost > 0 else float("nan")
        order = ORDINAL_COLS.get(source_column)
        if order and current in {"none", "None"}:
            verdict = "Feature absent"
        elif order and current == order[-1]:
            verdict = "At highest grade"
        elif net > 0:
            verdict = "Lift exceeds cost"
        else:
            verdict = "Cost meets or exceeds lift"
        rows.append(
            GuidanceRow(
                feature=label,
                current_value=current,
                estimated_lift=lift,
                estimated_cost=cost,
                net_value=net,
                payback_ratio=payback,
                verdict=verdict,
            )
        )
    return sorted(rows, key=lambda row: row.net_value, reverse=True)


def gate_checks(verdict: UnderwritingVerdict, economics: EconomicsConfig) -> list[GateCheck]:
    """Evaluate the three underwriting checks for display.

    Mirrors ``classify_verdict``: the uncertainty cap is a hard override, the
    profit and loss checks each have an approve threshold and a looser refer
    (borderline) threshold. All thresholds come from the loaded economics
    config, so this panel and the engine's verdict share one source of truth.
    """
    uw = economics.flip.underwriting
    width = verdict.valuation.interval_width
    prob_above = verdict.prob_above_min_margin
    prob_loss = verdict.prob_loss

    width_status = "pass" if width <= uw.max_acceptable_interval_width_usd else "fail"
    if prob_above >= uw.approve_prob_above_min_margin:
        profit_status = "pass"
    elif prob_above >= uw.refer_prob_above_min_margin:
        profit_status = "borderline"
    else:
        profit_status = "fail"
    if prob_loss <= uw.approve_prob_loss_max:
        loss_status = "pass"
    elif prob_loss <= uw.refer_prob_loss_max:
        loss_status = "borderline"
    else:
        loss_status = "fail"

    return [
        GateCheck(
            name="Uncertainty check",
            status=width_status,
            detail=(
                f"Scenario range width {_money(width)}. "
                f"Maximum {_money(uw.max_acceptable_interval_width_usd)} for approval or referral."
            ),
        ),
        GateCheck(
            name="Profit check",
            status=profit_status,
            detail=(
                f"{_percent(prob_above)} of draws exceed "
                f"{_money(uw.minimum_underwrite_margin_buffer_usd)} in profit. "
                f"Approval requires ≥{_percent(uw.approve_prob_above_min_margin)}. "
                f"Referral requires ≥{_percent(uw.refer_prob_above_min_margin)}."
            ),
        ),
        GateCheck(
            name="Loss check",
            status=loss_status,
            detail=(
                f"{_percent(prob_loss)} of draws lose money. "
                f"Approval allows ≤{_percent(uw.approve_prob_loss_max)}. "
                f"Referral allows ≤{_percent(uw.refer_prob_loss_max)}."
            ),
        ),
    ]


def underwrite_property(
    artifacts: AppArtifacts,
    feature_overrides: dict[str, Any],
    purchase_price: float,
    renovation_tier: str,
    seed: int = 42,
) -> UnderwritingVerdict:
    """Return a full uncertainty-aware verdict for one property."""
    if purchase_price <= 0:
        raise ValueError("Purchase price must be positive.")
    if renovation_tier not in artifacts.economics.flip.renovation_tiers:
        raise ValueError(f"Unknown renovation tier: {renovation_tier}")

    property_frame = build_property_frame(artifacts, feature_overrides)
    valuation = _score_valuation(artifacts, property_frame)
    result = underwrite(
        arv_point=valuation.point_value,
        arv_lower=valuation.interval_low,
        arv_upper=valuation.interval_high,
        renovation_tier=renovation_tier,
        economics=artifacts.economics,
        purchase_price=purchase_price,
        uplift_mode="config",
        seed=seed,
    )
    renovation_cost = artifacts.economics.flip.renovation_tiers[renovation_tier].cost_usd
    draws = sample_flip_profit(
        arv_point=result.predicted_arv,
        arv_lower=result.interval_low,
        arv_upper=result.interval_high,
        renovation_cost=renovation_cost,
        economics=artifacts.economics,
        purchase_price=purchase_price,
        seed=seed,
    )
    return UnderwritingVerdict(
        valuation=ValuationResult(
            point_value=result.predicted_arv,
            interval_low=result.interval_low,
            interval_high=result.interval_high,
            interval_width=result.interval_width_dollars,
            nominal_coverage=valuation.nominal_coverage,
        ),
        base_valuation=valuation,
        uplift_mode=result.uplift_mode,
        uplift_amount=result.uplift_amount,
        verdict=result.verdict,
        reason=result.decision_note,
        renovation_tier=renovation_tier,
        purchase_price=result.purchase_price,
        expected_profit=result.expected_profit,
        profit_p10=result.profit_p10,
        profit_p90=result.profit_p90,
        prob_loss=result.prob_loss,
        prob_above_min_margin=result.prob_above_min_margin,
        profit_draws=draws,
        causal_guidance=renovation_guidance(artifacts, property_frame),
    )


# ── Formatting & design tokens ───────────────────────────────────────────────

# Chart chrome and series colors. The blue/red pair and the status colors were
# checked with the palette validator (CVD separation and 3:1 surface contrast).
_TOKENS: dict[str, str] = {
    "ink": "#0b0b0b",
    "ink_secondary": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "surface": "#fcfcfb",
    "value_blue": "#2a78d6",
    "loss_red": "#e34948",
    "status_good": "#176a3b",
    "status_warn": "#805400",
    "status_bad": "#a92d32",
}

_FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

_VERDICT_STYLE: dict[str, dict[str, str]] = {
    "APPROVE": {
        "icon": "✓",
        "color": _TOKENS["status_good"],
        "tint": "rgba(12, 163, 12, 0.08)",
        "headline": "Passes the screening criteria",
        "plain": "All three checks meet the approval thresholds for this scenario.",
    },
    "REFER": {
        "icon": "⚠",
        "color": _TOKENS["status_warn"],
        "tint": "rgba(250, 178, 25, 0.12)",
        "headline": "Send for manual review",
        "plain": "All referral thresholds are met. At least one approval threshold was missed.",
    },
    "DECLINE": {
        "icon": "✕",
        "color": _TOKENS["status_bad"],
        "tint": "rgba(208, 59, 59, 0.08)",
        "headline": "Fails the screening criteria",
        "plain": "At least one check is outside the allowed range for this scenario.",
    },
}

_GATE_CHIP: dict[str, tuple[str, str, str]] = {
    "pass": ("✓ PASS", _TOKENS["status_good"], "rgba(12, 163, 12, 0.10)"),
    "borderline": ("⚠ BORDERLINE", _TOKENS["status_warn"], "rgba(250, 178, 25, 0.14)"),
    "fail": ("✕ FAIL", _TOKENS["status_bad"], "rgba(208, 59, 59, 0.10)"),
}


def _money(value: float) -> str:
    """Format dollars for display, with a proper minus sign for losses."""
    if value < 0:
        return f"−${abs(value):,.0f}"
    return f"${value:,.0f}"


def _markdown_money(value: float) -> str:
    """Escape the currency symbol in Streamlit Markdown."""
    return _money(value).replace("$", r"\$")


def _percent(value: float) -> str:
    """Display simulated shares at the resolution of the default 10,000 draws."""
    return f"{value * 100:.2f}".removesuffix(".00") + "%"


def _load_for_streamlit() -> AppArtifacts:
    """Streamlit-cached wrapper around the artifact loader."""
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def _cached() -> AppArtifacts:
        return load_app_artifacts()

    return cast(AppArtifacts, _cached())


# ── Charts ───────────────────────────────────────────────────────────────────


def _base_layout(fig: Any, height: int) -> None:
    """Shared chart chrome: quiet axes, transparent surface, system font."""
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 44, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": _FONT, "color": _TOKENS["ink_secondary"], "size": 13},
        hoverlabel={"font": {"family": _FONT, "size": 13}},
    )


def _interval_chart(verdict: UnderwritingVerdict) -> Any:
    """One horizontal band: the 90% value range, the best guess, and your price.

    Single series, so identity is carried by direct labels rather than a
    legend; the purchase price is a labeled reference line, not a series.
    """
    import plotly.graph_objects as go

    v = verdict.valuation
    lo, hi, point, price = v.interval_low, v.interval_high, v.point_value, verdict.purchase_price
    span_lo = min(lo, price, point)
    span_hi = max(hi, price, point)
    pad = (span_hi - span_lo) * 0.10 or 1.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=[""],
            x=[hi - lo],
            base=[lo],
            orientation="h",
            width=0.28,
            marker={"color": _TOKENS["value_blue"], "cornerradius": 4},
            hovertemplate=(f"Scenario resale range<br>{_money(lo)} to {_money(hi)}<extra></extra>"),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[point],
            y=[""],
            mode="markers",
            marker={
                "color": _TOKENS["ink"],
                "size": 14,
                "line": {"color": _TOKENS["surface"], "width": 2},
            },
            hovertemplate=f"Model's best guess: {_money(point)}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_annotation(
        x=point,
        y=0.34,
        yref="y",
        text=f"Best guess {_money(point)}",
        showarrow=False,
        font={"color": _TOKENS["ink"], "size": 13},
        yanchor="bottom",
    )
    fig.add_annotation(
        x=lo,
        y=-0.36,
        yref="y",
        text=_money(lo),
        showarrow=False,
        font={"color": _TOKENS["ink_secondary"], "size": 12},
        xanchor="left",
        yanchor="top",
    )
    fig.add_annotation(
        x=hi,
        y=-0.36,
        yref="y",
        text=_money(hi),
        showarrow=False,
        font={"color": _TOKENS["ink_secondary"], "size": 12},
        xanchor="right",
        yanchor="top",
    )
    fig.add_vline(
        x=price,
        line_color=_TOKENS["ink_secondary"],
        line_dash="dash",
        line_width=1.5,
        annotation_text=f"Offer {_money(price)}",
        annotation_position="top",
        annotation_font={"color": _TOKENS["ink"], "size": 13},
    )
    fig.update_xaxes(
        range=[span_lo - pad, span_hi + pad],
        tickformat="$,.0f",
        nticks=5,
        showgrid=False,
        zeroline=False,
        linecolor=_TOKENS["axis"],
        tickfont={"color": _TOKENS["muted"], "size": 12},
    )
    fig.update_yaxes(visible=False, range=[-0.8, 0.9])
    _base_layout(fig, height=190)
    return fig


def _profit_chart(verdict: UnderwritingVerdict) -> Any:
    """Histogram of the simulated outcomes, split at break-even.

    Bins are computed once with numpy and split by sign, so the loss (red) and
    profit (blue) traces sit on one shared grid and zero is always a bin edge.
    """
    import plotly.graph_objects as go

    draws = np.asarray(verdict.profit_draws, dtype=float)
    n = len(draws)
    lo, hi = float(draws.min()), float(draws.max())
    raw_step = (hi - lo) / 48 if hi > lo else 1.0
    magnitude = 10 ** np.floor(np.log10(raw_step))
    step = float(np.ceil(raw_step / magnitude) * magnitude)
    start = float(np.floor(lo / step) * step)
    stop = max(float(np.ceil(hi / step) * step), start + step)
    edges = np.arange(start, stop + step / 2, step)
    counts, edges = np.histogram(draws, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2

    fig = go.Figure()
    for label, color, mask in (
        ("Loses money", _TOKENS["loss_red"], centers < 0),
        ("Makes money", _TOKENS["value_blue"], centers >= 0),
    ):
        if not mask.any():
            continue
        custom = [
            (_money(float(left)), _money(float(right)))
            for left, right in zip(edges[:-1][mask], edges[1:][mask], strict=True)
        ]
        fig.add_trace(
            go.Bar(
                x=centers[mask],
                y=counts[mask],
                width=step * 0.92,
                name=label,
                marker={"color": color, "cornerradius": 2},
                customdata=custom,
                hovertemplate=(
                    "%{customdata[0]} to %{customdata[1]}<br>"
                    f"%{{y:,}} of {n:,} simulations<extra>%{{fullData.name}}</extra>"
                ),
            )
        )
    # Break-even needs no text label: the red/blue split, the $0 tick, and the
    # legend already say it. Label only the average, on whichever side of its
    # line has more room, so the two reference lines never collide.
    fig.add_vline(x=0, line_color=_TOKENS["ink"], line_width=1.5)
    mean_profit = verdict.expected_profit
    mean_on_left_half = mean_profit <= (float(edges[0]) + float(edges[-1])) / 2
    fig.add_vline(
        x=mean_profit,
        line_color=_TOKENS["ink_secondary"],
        line_dash="dash",
        line_width=1.5,
    )
    fig.add_annotation(
        x=mean_profit,
        y=1.0,
        yref="paper",
        yanchor="bottom",
        xanchor="left" if mean_on_left_half else "right",
        text=f"Average {_money(mean_profit)}",
        showarrow=False,
        font={"color": _TOKENS["ink"], "size": 13},
    )
    fig.update_xaxes(
        tickformat="$,.0f",
        showgrid=False,
        zeroline=False,
        linecolor=_TOKENS["axis"],
        tickfont={"color": _TOKENS["muted"], "size": 12},
        title={"text": "Profit or loss on this deal", "font": {"size": 13}},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=_TOKENS["grid"],
        gridwidth=1,
        zeroline=False,
        tickfont={"color": _TOKENS["muted"], "size": 12},
        title={"text": "Simulations", "font": {"size": 13}},
    )
    fig.update_layout(
        barmode="overlay",
        bargap=0,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.06,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 13},
        },
    )
    _base_layout(fig, height=320)
    return fig


def _guidance_frame(verdict: UnderwritingVerdict) -> pd.DataFrame:
    """Guidance rows as a display frame with icon-carrying verdict chips."""
    frame = pd.DataFrame([asdict(row) for row in verdict.causal_guidance])
    if frame.empty:
        return frame
    return frame.rename(
        columns={
            "feature": "Upgrade",
            "current_value": "Input grade or count",
            "estimated_lift": "Estimated lift",
            "estimated_cost": "Cost assumption",
            "net_value": "Lift less cost",
            "payback_ratio": "Lift per $1",
            "verdict": "Screening note",
        }
    )


# ── Streamlit layout ─────────────────────────────────────────────────────────


def _inject_css() -> None:
    """Small, scoped style block for the custom banner and check rows."""
    import streamlit as st

    st.markdown(
        """
        <style>
        .moe-banner {
            display: flex; align-items: flex-start; gap: 14px;
            padding: 18px 20px; border-radius: 10px; margin-bottom: 4px;
        }
        .moe-banner .moe-icon {
            font-size: 26px; line-height: 1; font-weight: 700; margin-top: 2px;
        }
        .moe-banner .moe-verdict {
            font-size: 15px; font-weight: 700; letter-spacing: 0.08em;
        }
        .moe-banner .moe-headline {
            font-size: 22px; font-weight: 700; color: #0b0b0b; margin: 2px 0 6px 0;
        }
        .moe-banner .moe-plain { font-size: 14px; color: #52514e; margin: 0; }
        .moe-check {
            display: flex; align-items: flex-start; gap: 12px;
            padding: 12px 14px; border-radius: 8px; margin-bottom: 8px;
            background: #f7f6f3;
        }
        .moe-chip {
            font-size: 12px; font-weight: 700; letter-spacing: 0.05em;
            padding: 3px 10px; border-radius: 999px; white-space: nowrap;
            margin-top: 1px;
        }
        .moe-check .moe-q { font-size: 14px; font-weight: 600; color: #0b0b0b; margin: 0; }
        .moe-check .moe-d { font-size: 13px; color: #52514e; margin: 3px 0 0 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_verdict_banner(verdict: UnderwritingVerdict) -> None:
    """Big, unambiguous verdict with a plain-English meaning and the engine's note."""
    import streamlit as st

    style = _VERDICT_STYLE.get(verdict.verdict, _VERDICT_STYLE["DECLINE"])
    st.markdown(
        f"""
        <div class="moe-banner" style="background:{style["tint"]};
             border-left: 5px solid {style["color"]};">
          <div class="moe-icon" style="color:{style["color"]};">{style["icon"]}</div>
          <div>
            <div class="moe-verdict" style="color:{style["color"]};">{verdict.verdict}</div>
            <div class="moe-headline">{style["headline"]}</div>
            <p class="moe-plain">{style["plain"]}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_gate_checks(verdict: UnderwritingVerdict, economics: EconomicsConfig) -> None:
    """The three checks behind the verdict, each with its numbers and threshold."""
    import streamlit as st

    checks = gate_checks(verdict, economics)
    st.subheader("Decision checks")
    for check in checks:
        label, color, tint = _GATE_CHIP[check.status]
        st.markdown(
            f"""
            <div class="moe-check">
              <span class="moe-chip" style="color:{color}; background:{tint};">{label}</span>
              <div>
                <p class="moe-q">{check.name}</p>
                <p class="moe-d">{check.detail}</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if checks[0].status == "fail":
        st.caption(
            "The offer price changes the profit and loss checks. "
            "The valuation range width stays the same for this property and renovation plan."
        )


def _render_methods(verdict: UnderwritingVerdict, economics: EconomicsConfig) -> None:
    """Show the valuation-to-decision calculation and loaded assumptions."""
    import streamlit as st

    flip = economics.flip
    base = verdict.base_valuation
    adjusted = verdict.valuation
    renovation_cost = flip.renovation_tiers[verdict.renovation_tier].cost_usd
    uplift_basis = (
        "sum of the tier's configured Phase 3 DML estimates"
        if verdict.uplift_mode == "causal"
        else "configured percentage for the tier"
    )
    with st.expander("How this deal was evaluated"):
        st.markdown(
            f"""
1. **Value the input profile.** Phase 1 LightGBM predicts log sale price and applies a
   retransformation correction to get **{_markdown_money(base.point_value)}**. Phase 2 fits
   lower and upper quantile models and adjusts both bounds using a separate calibration set. The
   base {base.nominal_coverage:.0%} interval is **{_markdown_money(base.interval_low)} to
   {_markdown_money(base.interval_high)}**.
2. **Apply the renovation assumption.** The {uplift_basis} adds
   **{_markdown_money(verdict.uplift_amount)}** to the point estimate. The same shift or percentage
   applies to both bounds. The adjusted estimate is **{_markdown_money(adjusted.point_value)}**.
3. **Simulate net profit.** Draw resale values from a Normal distribution centered on the
   scenario estimate. Divide the scenario range width by `2 × {flip.arv_normal_z:g}` for
   its standard deviation. Draw holding times from a truncated Normal centered at
   {flip.holding_period_months_base:g} months with a standard deviation of
   {flip.holding_period_months_std:g}, bounded to {flip.holding_period_months_min:g} to
   {flip.holding_period_months_max:g} months.
4. **Subtract the costs for each draw.** Subtract the {_markdown_money(verdict.purchase_price)}
   purchase price, {_markdown_money(renovation_cost)} renovation budget,
   {flip.transaction_cost_pct:.1%} of purchase price for transaction costs, and
   {flip.holding_cost_monthly_pct:.1%} of purchase price per month for carrying costs.
   Financing is modeled as an all-cash purchase. Apply the three decision checks above
   to the resulting draw shares and range width.
"""
        )
        st.caption(
            "Calibration was assessed on observed Ames sale prices before any scenario "
            "adjustment. Renovation lift and the resale distribution are modeling assumptions. "
            "The resulting profit and loss shares have no observed flip outcomes for validation."
        )
    with st.expander("Economic configuration"):
        st.json(flip.model_dump(mode="json"), expanded=False)


def _input_overrides(artifacts: AppArtifacts) -> tuple[dict[str, Any], float, str]:
    """Sidebar inputs: describe the house, then set the deal."""
    import streamlit as st

    defaults = artifacts.defaults
    options = artifacts.options
    st.sidebar.title("Underwrite a house")
    st.sidebar.caption(
        "The screen updates with each input. Remaining property fields use Ames medians or modes."
    )

    st.sidebar.header("Offer")
    purchase_price = st.sidebar.number_input(
        "Purchase price ($)",
        10_000,
        1_000_000,
        125_000,
        step=1_000,
        help="The acquisition price before renovation and other costs.",
    )
    tiers = artifacts.economics.flip.renovation_tiers
    tier = st.sidebar.selectbox(
        "Renovation plan",
        list(tiers),
        format_func=lambda name: f"{name.title()} ({_money(tiers[name].cost_usd)})",
        help="Each plan sets a budget and a resale uplift assumption.",
    )
    st.sidebar.caption(f"Scope: {tiers[str(tier)].scope}")

    st.sidebar.header("Property")
    neighborhood_options = options.get("Neighborhood", ["NAmes"])
    kitchen_options = options.get("KitchenQual", ["TA", "Gd", "Ex"])
    garage_finish_options = options.get("GarageFinish", ["None", "Unf", "RFn", "Fin"])

    overrides = {
        "Neighborhood": st.sidebar.selectbox(
            "Neighborhood",
            neighborhood_options,
            index=neighborhood_options.index(defaults.get("Neighborhood"))
            if defaults.get("Neighborhood") in neighborhood_options
            else 0,
            help="Ames district code. NAmes represents North Ames.",
        ),
        "GrLivArea": st.sidebar.number_input(
            "Living area (sq ft)",
            400,
            6000,
            int(defaults.get("GrLivArea") or 1500),
            step=50,
            help="Finished above-ground living area in square feet.",
        ),
        "OverallQual": st.sidebar.slider(
            "Overall quality (1–10)",
            1,
            10,
            int(defaults.get("OverallQual") or 6),
            help="The assessor's overall material and finish rating. "
            "5–6 is average; 8+ is high-end.",
        ),
        "YearBuilt": st.sidebar.number_input(
            "Year built",
            1870,
            2010,
            int(defaults.get("YearBuilt") or 1970),
            step=1,
            help="The dataset covers sales from 2006–2010, so 2010 is the newest possible build.",
        ),
        "FullBath": st.sidebar.number_input(
            "Full baths",
            0,
            5,
            int(defaults.get("FullBath") or 2),
            step=1,
            help="Above-ground full bathrooms.",
        ),
        "HalfBath": st.sidebar.number_input(
            "Half baths",
            0,
            4,
            int(defaults.get("HalfBath") or 0),
            step=1,
            help="Above-ground half bathrooms (no shower/tub).",
        ),
        "KitchenQual": st.sidebar.selectbox(
            "Kitchen quality",
            kitchen_options,
            index=kitchen_options.index(defaults.get("KitchenQual"))
            if defaults.get("KitchenQual") in kitchen_options
            else 0,
            help="Ames quality codes: Po=poor, Fa=fair, TA=typical/average, Gd=good, Ex=excellent.",
        ),
        "TotalBsmtSF": st.sidebar.number_input(
            "Basement area (sq ft)",
            0,
            4000,
            int(defaults.get("TotalBsmtSF") or 900),
            step=50,
            help="Total basement footprint, finished or not. 0 means no basement.",
        ),
        "GarageCars": st.sidebar.number_input(
            "Garage spaces",
            0,
            5,
            int(defaults.get("GarageCars") or 2),
            step=1,
            help="Car capacity of the garage. 0 means no garage.",
        ),
        "GarageFinish": st.sidebar.selectbox(
            "Garage finish",
            garage_finish_options,
            index=garage_finish_options.index(defaults.get("GarageFinish"))
            if defaults.get("GarageFinish") in garage_finish_options
            else 0,
            help="Unf means unfinished, RFn means rough-finished, and Fin means finished.",
        ),
    }

    return overrides, float(purchase_price), str(tier)


def main() -> None:
    """Streamlit application entry point."""
    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover - import-time user path
        raise ImportError("Streamlit is required for the app. Install with `make setup`.") from exc

    st.set_page_config(
        page_title="Margin of Error | Property Underwriting",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="auto",
    )
    _inject_css()

    st.title("Margin of Error")
    st.caption(
        "A fix-and-flip screening tool based on Ames, Iowa sales from 2006 to 2010. "
        "Adjust the property or offer to see which checks drive the decision."
    )

    try:
        artifacts = _load_for_streamlit()
    except ArtifactLoadError as exc:
        st.error(str(exc))
        st.code("make train uncertainty app-artifacts", language="bash")
        return

    overrides, purchase_price, tier = _input_overrides(artifacts)

    try:
        verdict = underwrite_property(artifacts, overrides, purchase_price, tier)
    except Exception as exc:  # pragma: no cover - defensive user-facing path
        st.error(f"Could not underwrite this property: {exc}")
        return

    _render_verdict_banner(verdict)
    _render_gate_checks(verdict, artifacts.economics)

    st.divider()
    st.subheader("Resale valuation")
    st.caption(
        "The band shows the base sale-price interval adjusted by the selected renovation "
        "assumption. The dot is the adjusted point estimate. The dashed line is the offer."
    )
    v = verdict.valuation
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scenario point estimate", _money(v.point_value))
    c2.metric("Resale range low", _money(v.interval_low))
    c3.metric("Resale range high", _money(v.interval_high))
    c4.metric("Range width", _money(v.interval_width))
    st.plotly_chart(_interval_chart(verdict), width="stretch", config={"displayModeBar": False})

    st.divider()
    st.subheader("Simulated profit")
    flip = artifacts.economics.flip
    reno_cost = flip.renovation_tiers[verdict.renovation_tier].cost_usd
    mao = maximum_allowable_offer(v.point_value, reno_cost, flip)
    st.caption(
        f"{len(verdict.profit_draws):,} draws at a {_markdown_money(verdict.purchase_price)} offer "
        f"and {_markdown_money(reno_cost)} renovation budget. A reference offer is "
        f"{_markdown_money(mao)} using {flip.acquisition_arv_factor:.0%} of estimated resale value "
        "less the renovation budget."
    )
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Mean profit", _money(verdict.expected_profit))
    p2.metric("10th percentile", _money(verdict.profit_p10), help="10% of draws end lower.")
    p3.metric("90th percentile", _money(verdict.profit_p90), help="10% of draws end higher.")
    p4.metric("Draws below $0", _percent(verdict.prob_loss))
    st.plotly_chart(_profit_chart(verdict), width="stretch", config={"displayModeBar": False})
    st.caption("Loss and profit shares describe the simulation under the configured assumptions.")

    _render_methods(verdict, artifacts.economics)
    guidance = _guidance_frame(verdict)
    if not guidance.empty:
        st.divider()
        st.subheader("Renovation estimates")
        st.caption(
            "Phase 3 uses cross-fitted double machine learning to adjust for measured "
            "differences between Ames properties. Lift estimates are market averages. "
            "The comparison uses configured costs and can be biased by unmeasured factors. "
            "Rows describe individual upgrades. The selected plan uses its own tier assumptions."
        )
        st.dataframe(
            guidance,
            hide_index=True,
            width="stretch",
            column_config={
                "Estimated lift": st.column_config.NumberColumn(
                    format="dollar", help="Adjusted average resale estimate per step or unit."
                ),
                "Cost assumption": st.column_config.NumberColumn(format="dollar"),
                "Lift less cost": st.column_config.NumberColumn(format="dollar"),
                "Lift per $1": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    st.caption("See `docs/APP_GUIDE.md` for worked examples and the evaluation design.")


if __name__ == "__main__":
    main()
