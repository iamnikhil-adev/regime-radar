import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from regime_radar.backtest import backtest
from regime_radar.config import TRAIN_END
from regime_radar.features import build_features
from regime_radar.regimes import MODEL_INPUTS, assign_regimes

st.set_page_config(page_title="Regime Radar", page_icon="📡", layout="wide")

REGIMES = {  # colour (r,g,b) and a one-line plain-English meaning for each regime
    "Calm uptrend": ("52,211,153", "Prices drifting up with low volatility."),
    "Choppy / transition": ("148,163,184", "Mixed signals. The market is between moods."),
    "Grinding down": ("251,146,60", "Soft and uneasy: prices slipping, some stress."),
    "High-volatility stress": ("248,113,113", "Big swings and high fear."),
}
BLUE, AMBER = "#7aa2ff", "#fbbf24"
DISCLAIMER = "Educational project. Not investment advice. Free data can be wrong or late."

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, button, input { font-family: 'Inter', sans-serif; }
.stApp {
  background-color: #070b14;
  background-image:
    radial-gradient(900px 640px at 8% -8%, rgba(59,110,255,.42), transparent 62%),
    radial-gradient(800px 600px at 98% 4%, rgba(168,85,247,.32), transparent 62%),
    radial-gradient(900px 700px at 55% 115%, rgba(20,184,166,.26), transparent 62%);
  background-attachment: fixed;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1180px; padding-top: 2.2rem; }

/* the glass recipe: translucent fill, blur, hairline border, top highlight, soft shadow */
.glass, [class*="st-key-glass"], [data-testid="stExpander"] {
  background: linear-gradient(135deg, rgba(255,255,255,.10), rgba(255,255,255,.04));
  -webkit-backdrop-filter: blur(20px) saturate(150%); backdrop-filter: blur(20px) saturate(150%);
  border: 1px solid rgba(255,255,255,.13); border-radius: 22px;
  box-shadow: 0 10px 40px rgba(0,0,0,.38), inset 0 1px 0 rgba(255,255,255,.16);
}
[class*="st-key-glass"] { padding: 1rem 1.2rem; }
[data-testid="stExpander"] details { border: none; }
.glass { padding: 1.3rem 1.5rem; }

.brand { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:.8rem; margin-bottom:1.1rem; }
.brand h1 { margin:0; padding:0; font-size:2.3rem; font-weight:800; letter-spacing:-.03em;
  background: linear-gradient(90deg,#fff,#9db8ff 60%,#c4a1ff); -webkit-background-clip:text; background-clip:text; color:transparent; }
.brand p { margin:.15rem 0 0; color:rgba(232,236,245,.62); font-size:.95rem; }
.chip { display:inline-flex; align-items:center; gap:.5rem; padding:.4rem .85rem; border-radius:999px; font-size:.82rem;
  background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.14); color:rgba(232,236,245,.85);
  -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px); }
.dot { width:8px; height:8px; border-radius:50%; background:#34d399; box-shadow:0 0 0 0 rgba(52,211,153,.7); animation:pulse 2s infinite; }
@keyframes pulse { 70% { box-shadow:0 0 0 9px rgba(52,211,153,0); } 100% { box-shadow:0 0 0 0 rgba(52,211,153,0); } }

/* tabs as a glass pill bar */
[role="tablist"] { gap:.25rem; padding:.3rem; width:fit-content; max-width:100%; border-radius:999px; border-bottom:none;
  background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.12);
  -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px); box-shadow: inset 0 1px 0 rgba(255,255,255,.12); }
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none !important; }
[role="tab"] { border-radius:999px; padding:.45rem 1.05rem; height:auto; color:rgba(232,236,245,.7); }
[role="tab"] p { font-size:.92rem; font-weight:500; }
[role="tab"][aria-selected="true"] { background:rgba(255,255,255,.16); color:#fff;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.25), 0 4px 14px rgba(0,0,0,.25); }
[role="tabpanel"] { padding-top:1.3rem; }
[role="tab"] { transition: background .3s ease, color .3s ease, box-shadow .3s ease; }
[role="tab"]:hover { color:#fff; background:rgba(255,255,255,.08); }

/* tab switch: each block rises and fades in, one after another. Opacity + transform only, so the glass blur survives */
@keyframes rise { from { opacity:0; transform: translateY(14px); } to { opacity:1; transform:none; } }
/* the whole panel slides in from the side the new tab sits on (direction is set by the script in main) */
@keyframes slide-fwd { from { opacity:0; transform: translateX(90px); } to { opacity:1; transform:none; } }
@keyframes slide-back { from { opacity:0; transform: translateX(-90px); } to { opacity:1; transform:none; } }
[role="tabpanel"] { animation: slide-fwd .55s cubic-bezier(.22,1,.36,1) both; }
:root[data-dir="back"] [role="tabpanel"] { animation-name: slide-back; }
.block-container { overflow-x: clip; }
[data-testid="stElementContainer"]:has(iframe[height="0"]) { position:absolute; height:0; overflow:hidden; }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
[role="tabpanel"] [data-testid="stElementContainer"], [role="tabpanel"] .element-container {
  animation: rise .6s cubic-bezier(.2,.8,.2,1) both; }
[role="tabpanel"] [data-testid="stElementContainer"]:nth-child(2) { animation-delay:.08s; }
[role="tabpanel"] [data-testid="stElementContainer"]:nth-child(3) { animation-delay:.16s; }
[role="tabpanel"] [data-testid="stElementContainer"]:nth-child(4) { animation-delay:.24s; }
[role="tabpanel"] [data-testid="stElementContainer"]:nth-child(n+5) { animation-delay:.32s; }
.bar > i { transform-origin:left; animation: grow 1s .3s cubic-bezier(.2,.8,.2,1) both; }
.tile, .step { animation: rise .6s cubic-bezier(.2,.8,.2,1) both; }
.tile:nth-child(2), .step:nth-child(2) { animation-delay:.07s; } .tile:nth-child(3), .step:nth-child(3) { animation-delay:.14s; }
.tile:nth-child(4), .step:nth-child(4) { animation-delay:.21s; } .tile:nth-child(5), .step:nth-child(5) { animation-delay:.28s; }
.tile:nth-child(6), .step:nth-child(6) { animation-delay:.35s; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

/* hero */
.hero { position:relative; overflow:hidden; }
.hero::before { content:""; position:absolute; width:420px; height:420px; right:-120px; top:-160px; border-radius:50%;
  background: radial-gradient(circle, rgba(var(--c),.45), transparent 68%); filter: blur(8px); }
.hero .lab { font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:rgba(232,236,245,.55); }
.hero .name { position:relative; font-size:3.1rem; font-weight:800; letter-spacing:-.035em; line-height:1.1; margin:.35rem 0 .3rem; color:rgb(var(--c)); text-shadow:0 0 36px rgba(var(--c),.45); }
.hero .sub { position:relative; font-size:1.05rem; color:rgba(232,236,245,.78); margin-bottom:1.1rem; }
.bar { position:relative; height:8px; border-radius:99px; background:rgba(255,255,255,.1); max-width:420px; overflow:hidden; }
.bar > i { display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,rgba(var(--c),.55),rgb(var(--c))); }
.hero .conf { position:relative; font-size:.85rem; color:rgba(232,236,245,.7); margin-top:.5rem; }

/* stat tiles */
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:1rem; margin:1.1rem 0; }
.tile { padding:1.05rem 1.2rem; }
.tile .k { font-size:.78rem; color:rgba(232,236,245,.6); }
.tile .v { font-size:1.85rem; font-weight:700; letter-spacing:-.02em; margin:.2rem 0; }
.tile .t { font-size:.78rem; color:rgba(232,236,245,.5); }
.glass ul { margin:.2rem 0 0; padding-left:1.1rem; } .glass li { margin:.4rem 0; color:rgba(232,236,245,.88); }
.note { font-size:.85rem; color:rgba(232,236,245,.55); margin-top:.9rem; }

/* backtest table */
.tw { overflow-x:auto; }
table.bt { width:100%; border-collapse:collapse; font-size:.88rem; font-variant-numeric:tabular-nums; }
.bt th { text-align:right; font-weight:600; font-size:.74rem; letter-spacing:.06em; text-transform:uppercase; color:rgba(232,236,245,.55); padding:.55rem .7rem; border-bottom:1px solid rgba(255,255,255,.14); }
.bt td { text-align:right; padding:.6rem .7rem; border-bottom:1px solid rgba(255,255,255,.06); }
.bt th:first-child, .bt td:first-child { text-align:left; }
.bt tr:last-child td { border-bottom:none; }
.bt .pos { color:#34d399; } .bt .neg { color:#f87171; }
.pill { display:inline-block; padding:.12rem .55rem; border-radius:99px; font-size:.74rem; background:rgba(255,255,255,.1); }
.bt .pill.pos { background:rgba(52,211,153,.18); color:#6ee7b7; } .bt .pill.neg { background:rgba(248,113,113,.18); color:#fca5a5; }
.rd { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:.5rem; }

.caution { margin-top:1rem; padding:.9rem 1.1rem; border-radius:16px; font-size:.88rem; color:rgba(253,230,138,.95);
  background:rgba(251,191,36,.09); border:1px solid rgba(251,191,36,.25); }

/* method cards */
.steps { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:1rem; }
.step .n { font-size:2.4rem; font-weight:800; line-height:1; color:rgba(255,255,255,.14); }
.step h4 { margin:.3rem 0 .4rem; font-size:1.05rem; } .step p { margin:0; color:rgba(232,236,245,.75); font-size:.92rem; }
.foot { text-align:center; margin-top:1.6rem; } .foot .chip { font-size:.78rem; }
</style>
"""


def html(s: str):
    """st.markdown treats indented lines as code, so flatten the markup to one line."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def footer():
    html(f'<div class="foot"><span class="chip">{DISCLAIMER}</span></div>')


@st.cache_data
def load():
    df = assign_regimes(build_features())
    return df, backtest(df), backtest(df, out_of_sample=False)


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


def style_fig(fig: go.Figure, height: int) -> go.Figure:
    """Transparent chart so the glass card shows through."""
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, sans-serif", color="rgba(232,236,245,.8)"), margin=dict(t=10, l=10, r=10, b=10),
                      legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="rgba(14,20,36,.92)", bordercolor="rgba(255,255,255,.2)"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zeroline=False)
    return fig


def backtest_table(t: pd.DataFrame) -> str:
    pct = lambda v: f"{v:+.2%}"
    cls = lambda v: "pos" if v > 0 else "neg"
    rows = ""
    for r in t.itertuples():
        clear = r.ci_lo > 0 or r.ci_hi < 0
        rows += (f'<tr><td><span class="rd" style="background:rgb({REGIMES[r.regime][0]})"></span>{r.regime}</td>'
                 f'<td>{r.horizon} days</td><td>{r.n}</td><td>{pct(r.mean)}</td><td>{pct(r.median)}</td>'
                 f'<td>{r.hit_rate:.1%}</td><td>{pct(r.base_mean)}</td><td class="{cls(r.diff)}">{pct(r.diff)}</td>'
                 f'<td>{pct(r.ci_lo)} to {pct(r.ci_hi)}</td>'
                 f'<td><span class="pill {cls(r.diff) if clear else ""}">{"yes" if clear else "no"}</span></td></tr>')
    head = "".join(f"<th>{h}</th>" for h in ["Regime", "Looking ahead", "Days", "Avg return", "Median", "Share up",
                                             "All-days avg", "Difference", "90% interval", "Clear of zero?"])
    return f'<div class="tw"><table class="bt"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


html(CSS)
# Streamlit has no tab-change hook: remember which way the user clicked so CSS can slide left or right.
# shortcut: needs a same-origin component iframe (true on localhost and Streamlit Cloud), else it just slides one way.
components.html("""<script>
const p = window.parent, d = p.document;
if (!p.__rrDir) { p.__rrDir = true;
  d.addEventListener('click', e => {
    const t = e.target.closest('[role=tab]'); if (!t) return;
    const tabs = [...d.querySelectorAll('[role=tab]')];
    d.documentElement.dataset.dir = tabs.indexOf(t) < tabs.findIndex(x => x.getAttribute('aria-selected') === 'true') ? 'back' : 'fwd';
  }, true);
}
</script>""", height=0)
df, oos, ins = load()
last = df.iloc[-1]
rgb, meaning = REGIMES[last.regime]

html(f"""<div class="brand"><div><h1>Regime Radar</h1>
<p>What kind of market are we in today? A daily read of Indian and global market data.</p></div>
<span class="chip"><span class="dot"></span>Data from {last.date:%d %b %Y}</span></div>""")
tab_today, tab_hist, tab_corr, tab_bt, tab_method = st.tabs(["Today", "History", "Correlations", "Backtest", "Method & limits"])

with tab_today:
    html(f"""<div class="glass hero" style="--c:{rgb}"><div class="lab">Today's regime</div>
<div class="name">{last.regime}</div><div class="sub">{meaning}</div>
<div class="bar"><i style="width:{last.prob:.0%}"></i></div>
<div class="conf">Model confidence in this label: <b>{last.prob:.0%}</b></div></div>""")

    typical = df[(df["regime"] == last.regime) & (df["date"] <= TRAIN_END)][MODEL_INPUTS].mean()
    labels = {"ret_20": "Nifty 20-day return", "vol_20": "Volatility (annualised)", "dd_60": "Drop from 60-day high",
              "vix": "India VIX", "inr_20": "USD/INR 20-day change", "corr_60_nifty_inr": "Nifty / USD-INR correlation"}
    fmt = lambda c, v: f"{v:.1%}" if c in {"ret_20", "vol_20", "dd_60", "inr_20"} else f"{v:.2f}"
    tiles = "".join(f'<div class="glass tile"><div class="k">{labels[c]}</div><div class="v">{fmt(c, last[c])}</div>'
                    f'<div class="t">Typical for this regime (2010-2018): {fmt(c, typical[c])}</div></div>' for c in MODEL_INPUTS)
    html(f'<div class="grid">{tiles}</div>')

    items = "".join(f"<li>{line}</li>" for line in explain(df))
    html(f"""<div class="glass"><b>In plain English</b><ul>{items}</ul>
<div class="note">A regime name describes the average of its group. Today can differ from that average, so check the numbers above.</div></div>""")
    footer()

with tab_hist:
    fig = go.Figure(go.Scatter(x=df["date"], y=df["nifty"], line=dict(color=BLUE, width=2), name="Nifty 50"))
    run = (df["regime"] != df["regime"].shift()).cumsum()
    # one list assigned at once: add_vrect in a loop is very slow for hundreds of bands
    fig.update_layout(shapes=[dict(type="rect", xref="x", yref="paper", x0=g["date"].iloc[0], x1=g["date"].iloc[-1], y0=0, y1=1,
                                   fillcolor=f"rgba({REGIMES[g['regime'].iloc[0]][0]},0.17)", line_width=0, layer="below")
                              for _, g in df.groupby(run)])
    for name, (c, _) in REGIMES.items():  # legend entries for the shading
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=f"rgb({c})"), name=name))
    style_fig(fig, 540).update_layout(yaxis_title="Nifty 50 (index level)")
    fig.update_xaxes(rangeslider=dict(visible=True, bgcolor="rgba(255,255,255,.04)", thickness=0.07))
    with st.container(key="glass_hist"):
        st.plotly_chart(fig, use_container_width=True)
    html('<div class="note">Shading shows which regime each day was assigned. The model learned from days up to 2018; from 2019 on it had not seen them.</div>')
    footer()

with tab_corr:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["corr_60_nifty_inr"], name="Nifty vs USD/INR", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["corr_60_nifty_sp"], name="Nifty vs S&P 500", line=dict(color=AMBER, width=2)))
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,.35)")
    style_fig(fig, 460).update_layout(yaxis=dict(title="60-day correlation", range=[-1, 1]))
    with st.container(key="glass_corr"):
        st.plotly_chart(fig, use_container_width=True)
    html("""<div class="glass"><b>How to read this</b><ul>
<li>Correlation says how closely two markets move together over the last 60 trading days: +1 means in step, 0 means unrelated, -1 means opposite.</li>
<li>A line rising toward +1 means markets are moving as one, which usually means less diversification.</li>
<li>A negative Nifty vs USD/INR value means the rupee tends to weaken when Nifty falls.</li></ul></div>""")
    footer()

with tab_bt:
    html(f"""<div class="glass"><b>Out of sample: what happened after each regime</b>
<div class="note" style="margin:.3rem 0 .9rem">Only days after {TRAIN_END}, which the model did not use to learn. Each row compares the average Nifty return over the next 5 or 20 trading days with the average over all days.</div>
{backtest_table(oos)}</div>""")
    html("""<div class="caution"><b>Caution.</b> Neighbouring days share most of their forward window, so they are not independent and the intervals
are too narrow. "Clear of zero" means the pattern held in this period, not that it will repeat.</div>""")
    st.write("")
    with st.expander("In-sample results (optimistic: the model was built on these days)"):
        html(backtest_table(ins))
    footer()

with tab_method:
    steps = [
        ("Data", "Daily closing prices from Yahoo Finance (Nifty 50, S&P 500, India VIX, gold, oil, USD/INR and more), refreshed every weekday. USD/INR is cross-checked against European Central Bank rates (Frankfurter)."),
        ("SQL features", "DuckDB window functions turn prices into 8 numbers per day (20-day return, volatility, drop from the 60-day high, VIX, rupee change, rolling correlations, gold). Each day only uses data up to that day."),
        ("Model", f"A Gaussian mixture groups days into 4 regimes by their feature values. It learned from 2010 to {TRAIN_END[:4]} only."),
        ("Naming", 'Names come from each group\'s averages by fixed rules (most volatile = "High-volatility stress", and so on), not from random group numbers.'),
        ("Backtest", f"For days after {TRAIN_END[:4]}, we measure Nifty's return over the next 5 and 20 trading days per regime and compare with all days, with bootstrap intervals."),
        ("Limits", "The model is fitted once and not retrained. Regimes are labels for the past and say little about the future. Free data can be wrong or late. Results are from one market over one period."),
    ]
    cards = "".join(f'<div class="glass step"><div class="n">{i:02d}</div><h4>{t}</h4><p>{d}</p></div>' for i, (t, d) in enumerate(steps, 1))
    html(f'<div class="steps">{cards}</div>')
    html('<div class="note" style="text-align:center">Sources: Yahoo Finance via yfinance; ECB rates via Frankfurter.</div>')
    footer()
