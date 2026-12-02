import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from regime_radar.backtest import backtest
from regime_radar.config import TRAIN_END
from regime_radar.features import build_features
from regime_radar.regimes import MODEL_INPUTS, assign_regimes

st.set_page_config(page_title="Regime Radar", layout="wide")
ACCENT = "#2563eb"
COLORS = {  # soft tints so the price line stays readable in light and dark themes
    "Calm uptrend": "34,160,90",
    "Choppy / transition": "140,140,140",
    "Grinding down": "235,150,40",
    "High-volatility stress": "220,50,50",
}
DISCLAIMER = "Educational project. Not investment advice. Free data can be wrong or late."


@st.cache_data
def load():
    df = assign_regimes(build_features())
    return df, backtest(df), backtest(df, out_of_sample=False)


def footer():
    st.divider()
    st.caption(DISCLAIMER)


def explain(df: pd.DataFrame) -> list[str]:
    """Plain-English sentences from today's numbers, ranked against the last 10 years."""
    now, past = df.iloc[-1], df.iloc[-2520:]
    pct = lambda col: (past[col] <= now[col]).mean()
    p = pct("vol_20")
    out = [f"Volatility is higher than on {p:.0%} of days in the last 10 years." if p > 0.5
           else f"Volatility is lower than on {1 - p:.0%} of days in the last 10 years."]
    high = f"sits {abs(now.dd_60):.1%} below its 60-day high." if now.dd_60 < -0.0005 else "is at its 60-day high."
    out.append(f"Nifty moved {now.ret_20:+.1%} over the last 20 trading days and {high}")
    out.append(f"India VIX (the market's fear gauge) is {now.vix:.1f}, higher than on {pct('vix'):.0%} of days in the last 10 years.")
    out.append(f"The rupee {'weakened' if now.inr_20 > 0 else 'strengthened'} {abs(now.inr_20):.1%} against the dollar over 20 days.")
    return out


df, oos, ins = load()
last = df.iloc[-1]
st.title("Regime Radar")
st.caption("What kind of market are we in today? A daily read of Indian and global market data.")
tab_today, tab_hist, tab_corr, tab_bt, tab_method = st.tabs(["Today", "History", "Correlations", "Backtest", "Method & limits"])

with tab_today:
    st.caption(f"Data from {last.date:%d %b %Y} (latest Nifty trading day)")
    st.markdown(f"<h1 style='color:{ACCENT};margin:0'>{last.regime}</h1>", unsafe_allow_html=True)
    st.metric("Model confidence in this label", f"{last.prob:.0%}")
    for line in explain(df):
        st.markdown(f"- {line}")
    st.subheader("Today vs the typical day in this regime")
    typical = df[(df["regime"] == last.regime) & (df["date"] <= TRAIN_END)][MODEL_INPUTS].mean()
    labels = {"ret_20": "Nifty 20-day return", "vol_20": "Volatility (annualised)", "dd_60": "Drop from 60-day high",
              "vix": "India VIX", "inr_20": "USD/INR 20-day change", "corr_60_nifty_inr": "Nifty / USD-INR correlation"}
    fmt = lambda c, v: f"{v:.1%}" if c in {"ret_20", "vol_20", "dd_60", "inr_20"} else f"{v:.2f}"
    st.table(pd.DataFrame({"Today": [fmt(c, last[c]) for c in MODEL_INPUTS],
                           "Typical (2010-2018 average)": [fmt(c, typical[c]) for c in MODEL_INPUTS]},
                          index=[labels[c] for c in MODEL_INPUTS]))
    st.caption("A regime name describes the average of its group. Today can differ from that average, so check the numbers above.")
    footer()

with tab_hist:
    fig = go.Figure(go.Scatter(x=df["date"], y=df["nifty"], line=dict(color=ACCENT, width=1.5), name="Nifty 50"))
    run = (df["regime"] != df["regime"].shift()).cumsum()
    # one list assigned at once: add_vrect in a loop is very slow for hundreds of bands
    fig.update_layout(shapes=[dict(type="rect", xref="x", yref="paper", x0=g["date"].iloc[0], x1=g["date"].iloc[-1], y0=0, y1=1,
                                   fillcolor=f"rgba({COLORS[g['regime'].iloc[0]]},0.13)", line_width=0, layer="below")
                              for _, g in df.groupby(run)])
    for name, rgb in COLORS.items():  # legend entries for the shading
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=f"rgba({rgb},0.7)"), name=name))
    fig.update_layout(height=520, xaxis=dict(rangeslider=dict(visible=True)), yaxis_title="Nifty 50 (index level)",
                      margin=dict(t=10), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Shading shows which regime each day was assigned. The model learned from days up to 2018; from 2019 on it had not seen them.")
    footer()

with tab_corr:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["corr_60_nifty_inr"], name="Nifty vs USD/INR", line=dict(color=ACCENT)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["corr_60_nifty_sp"], name="Nifty vs S&P 500", line=dict(color="#f59e0b")))
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(height=450, yaxis=dict(title="60-day correlation", range=[-1, 1]), margin=dict(t=10),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("Correlation says how closely two markets move together over the last 60 trading days: +1 means in step, "
                "0 means unrelated, -1 means opposite. A line rising toward +1 means markets are moving as one, which "
                "usually means less diversification. A negative Nifty vs USD/INR value means the rupee tends to weaken when Nifty falls.")
    footer()

with tab_bt:
    st.subheader("Out of sample: what happened after each regime")
    st.markdown(f"Only days after {TRAIN_END}, which the model did not use to learn. Each row compares the average Nifty "
                "return over the next 5 or 20 trading days with the average over all days.")

    def show(t: pd.DataFrame):
        v = pd.DataFrame({"Regime": t["regime"], "Days ahead": t["horizon"], "Days": t["n"], "Avg return": t["mean"],
                          "Median": t["median"], "Share up": t["hit_rate"], "All-days avg": t["base_mean"],
                          "Difference": t["diff"], "90% interval low": t["ci_lo"], "90% interval high": t["ci_hi"]})
        pc = ["Avg return", "Median", "Share up", "All-days avg", "Difference", "90% interval low", "90% interval high"]
        st.dataframe(v.style.format({c: "{:.1%}" if c == "Share up" else "{:+.2%}" for c in pc}),
                     hide_index=True, use_container_width=True)

    show(oos)
    st.info("Caution: neighbouring days share most of their forward window, so they are not independent and the intervals "
            "are too narrow. A difference whose interval avoids zero is a pattern in this period, not proof it will repeat.")
    with st.expander("In-sample results (optimistic: the model was built on these days)"):
        show(ins)
    footer()

with tab_method:
    st.markdown(f"""
1. **Data.** Daily closing prices from Yahoo Finance (Nifty 50, S&P 500, India VIX, gold, oil, USD/INR and more), refreshed every weekday. USD/INR is cross-checked against European Central Bank rates (Frankfurter).
2. **SQL features.** DuckDB window functions turn prices into 8 numbers per day (20-day return, volatility, drop from the 60-day high, VIX, rupee change, rolling correlations, gold). Each day only uses data up to that day.
3. **Model.** A Gaussian mixture groups days into 4 regimes by their feature values. It learned from 2010 to {TRAIN_END[:4]} only.
4. **Naming.** Names come from each group's averages by fixed rules (most volatile = "High-volatility stress", and so on), not from random group numbers.
5. **Backtest.** For days after {TRAIN_END[:4]}, we measure Nifty's return over the next 5 and 20 trading days per regime and compare with all days, with bootstrap intervals.
6. **Limits.** The model is fitted once and not retrained. Regimes are labels for the past and say little about the future. Free data can be wrong or late. Results are from one market over one period.

**Sources:** Yahoo Finance via yfinance; ECB rates via Frankfurter.
""")
    footer()
