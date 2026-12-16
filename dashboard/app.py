"""Run from the project root with streamlit run dashboard/app.py."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from contextlib import contextmanager

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard import visualizations as viz
from src.feature_engineering import DATA, DAY, MODEL, REPORTS
from src.predict import predict_from_bundle
from src.preprocessing import POLLUTANTS

PHASE2 = ROOT / "reports/phase2"
SEASONS = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]
SOURCE = "https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india"
st.set_page_config(page_title="AirPulse AI · India", page_icon="🌬️", layout="wide")
st.html("""
<style>
[data-testid="stMainBlockContainer"]{padding:3.4rem 3.2rem 2rem;max-width:1560px}
[data-testid="stSidebar"]{border-right:1px solid #20344a}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:0}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.32rem}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%!important;max-width:none!important;padding:.7rem .85rem;border-radius:10px;margin:0}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#172d46}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#103c42;box-shadow:inset 3px 0 #38d9c2}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{color:#59e2cd;font-weight:600}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible){outline:1px solid #38d9c2}
[data-testid="stSidebar"] [role="radiogroup"] label>div>div:first-child{display:none}
[data-testid="stSidebar"] [role="radiogroup"] p{font-size:.96rem;color:#bed0e3}
[data-testid="stSidebar"] [role="radiogroup"] span{margin-right:.45rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stMetric"]{background:#0e1e32}
[data-testid="stMetric"]{padding:1rem 1.2rem;border:1px solid #263b51;border-radius:14px}
[data-testid="stMetricValue"]{letter-spacing:-.04em;font-weight:650}
[data-testid="stMetricValue"]>div{font-size:clamp(1.3rem,2.2vw,2.2rem)}
[data-testid="stMetricLabel"] p{color:#b2c7da}
h1{font-size:2.25rem!important;letter-spacing:-.045em;padding:.1rem 0 .35rem!important}
h3{font-size:1.12rem!important;letter-spacing:-.01em;padding:0!important}
.brand{font-size:1.55rem;font-weight:750;letter-spacing:-.05em;display:flex;gap:10px;align-items:center;margin-bottom:1.6rem}
.kicker{color:#50d8c5;letter-spacing:.16em;font-weight:700;font-size:.72rem}
.sub{color:#a9bfd4;line-height:1.5;margin:0 0 .6rem}
.legend{display:grid;grid-template-columns:1fr 1fr;gap:.5rem 1.2rem;font-size:.85rem}
.legend div{display:flex;align-items:center;color:#c1d1e3;gap:.4rem}
.legend i{height:.58rem;width:.58rem;border-radius:50%;flex-shrink:0}
.legend b{margin-left:auto;color:#edf5ff}
@media(max-width:850px){[data-testid="stMainBlockContainer"]{padding:4rem 1rem 1rem}.legend{grid-template-columns:1fr}}
</style>
""")


@st.cache_data(show_spinner=False)
def read_table(path, version, dates, index, expected):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"{path.name} differs from the trained run. Regenerate with python -m src.train.")
    frame = pd.read_csv(BytesIO(payload), parse_dates=list(dates), index_col=index)
    frame.attrs["sha256"] = digest
    return frame


def table(path, dates=(), index=None, *, hashes=None):
    expected = hashes[path.name] if hashes is not None else None
    return read_table(path, path.stat().st_mtime_ns, dates, index, expected)


def training_record():
    return json.loads((MODEL.parent / "metadata.json").read_text())


@st.cache_resource(show_spinner=False)
def load_bundle(path, version, expected):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("Model differs from the trained run. Rebuild with python -m src.train.")
    try:
        bundle = joblib.load(BytesIO(payload))
        meta = bundle["metadata"]
        if meta["horizon_days"] != 1 or list(bundle["pipeline"].feature_names_in_) != meta["features"]:
            raise ValueError("The saved model and its schema disagree.")
        return bundle
    except Exception as exc:
        raise ValueError("Could not verify the model. Rebuild it with python -m src.train.") from exc


def bundle():
    version = MODEL.stat().st_mtime_ns
    record = training_record()
    model = load_bundle(MODEL, version, record["artifact_sha256"][MODEL.name])
    if model["metadata"]["data_sha256"] != record["data_sha256"]:
        raise ValueError("Model and training record refer to different data.")
    return model


def heading(title, description):
    st.html('<div class="kicker">INDIA &nbsp; / &nbsp; HISTORICAL AIR QUALITY</div>')
    st.title(title, anchor=False)
    st.html(f'<div class="sub">{description}</div>')


def metrics(*items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


@contextmanager
def panel(title, subtitle=""):
    with st.container(border=True):
        st.subheader(title, anchor=False)
        if subtitle:
            st.caption(subtitle)
        yield


def plot(fig):
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False, "scrollZoom": False})


def categories(rows):
    counts = rows.AQI_Bucket.value_counts()
    if counts.sum() == 0:
        st.info("No classified readings for this period.")
        return
    plot(viz.distribution(rows.AQI_Bucket))
    labels = "".join(f'<div><i style="background:{color}"></i>{name}'
                     f'<b>{counts.get(name, 0)/counts.sum():.1%}</b></div>'
                     for _, name, color in viz.BANDS)
    st.html(f'<div class="legend">{labels}</div>')


def date_range(start, end, key):
    dates = st.date_input("Observation period", (start, end), min_value=start, max_value=end,
                          format="DD/MM/YYYY", key=key)
    if len(dates) != 2:
        st.info("Choose an end date to complete the period.")
        st.stop()
    return pd.Timestamp(dates[0]), pd.Timestamp(dates[1])


def overview(data):
    heading("Air quality across India", "Explore historical pollution patterns, compare cities and replay next-day AQI forecasts with AirPulse AI.")
    observed = data.AQI.dropna()
    if observed.empty:
        st.warning("No AQI observations are available.")
        return
    metrics(("Reporting cities", data.City.nunique()), ("City-day records", f"{len(data):,}"),
            ("Mean AQI", f"{observed.mean():.1f}"), ("Median AQI", f"{observed.median():.0f}"))
    left, right = st.columns([1.65, 1])
    with left, panel("Historical AQI", "Monthly mean across reporting city-days · Full calendar months"):
        monthly = data.set_index("Date").AQI.resample("MS").mean()
        monthly = monthly[monthly.index + pd.offsets.MonthEnd(0) <= data.Date.max()]
        plot(viz.trends(monthly.to_frame("Monthly mean"), area=True, height=285))
    with right, panel("AQI categories", "Share of classified observations"):
        categories(data)
    st.caption(f"{len(observed):,} measured city-days · {data.AQI.isna().mean():.1%} missing AQI. "
               "Reporting cities change over time, so this average does not measure population exposure.")
    with panel("City coverage", "Recorded dates and observed AQI by city"):
        summary = data.groupby("City").agg(First=("Date", "min"), Last=("Date", "max"),
                                           Records=("AQI", "size"), Measured=("AQI", "count"),
                                           Mean=("AQI", "mean"), Median=("AQI", "median"))
        for col in ("First", "Last"):
            summary[col] = summary[col].dt.strftime("%d %b %Y")
        st.dataframe(summary.round(1), height=275)


def analytics(data):
    heading("Air Quality Analytics", "Explore observed concentrations and AQI within one city.")
    a, b, c = st.columns([1, 1.5, 1])
    cities = sorted(data.City.unique())
    city = a.selectbox("City", cities, index=cities.index("Kolkata") if "Kolkata" in cities else 0)
    local = data.loc[data.City.eq(city)]
    with b:
        start, end = date_range(local.Date.min(), local.Date.max(), f"range-{city}")
    field = c.selectbox("Pollutant or index", ["AQI", *POLLUTANTS])
    rows = local.loc[local.Date.between(start, end)]
    values = rows[field].dropna()
    if values.empty:
        st.warning(f"No measured {field} in this period. Try another field or date range.")
    else:
        metrics(("Observations", f"{len(values):,}"), ("Mean", f"{values.mean():.2f}"),
                ("Median", f"{values.median():.2f}"), ("Maximum", f"{values.max():.2f}"))
        unit = "AQI points" if field == "AQI" else "Source units · concentration units unverified"
        left, right = st.columns([1.55, 1])
        with left, panel(f"Monthly {field}", unit):
            monthly = rows.set_index("Date")[field].resample("MS").mean()
            plot(viz.trends(monthly.to_frame(field), field, area=True))
        with right, panel("Seasonal means", "Observed days within the selected range"):
            plot(viz.bars(rows.groupby("season")[field].mean().reindex(SEASONS).dropna()))
    left, right = st.columns([1.55, 1])
    with left, panel("Daily AQI distribution", "Number of observed days per AQI interval"):
        if rows.AQI.count():
            plot(viz.histogram(rows.AQI.dropna()))
        else:
            st.info("No measured AQI for these dates.")
    with right, panel("AQI categories"):
        categories(rows)


def compare(data):
    heading("City Comparison", "Compare AQI only on dates with observations in every selected city.")
    a, b = st.columns([1.6, 1])
    choices = sorted(data.City.unique())
    cities = a.multiselect("Cities", choices, default=[c for c in ["Kolkata", "Delhi", "Mumbai"] if c in choices],
                           max_selections=6)
    bounds = (data.Date.min(), data.Date.max())
    default = (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31"))
    if default[0] < bounds[0] or default[1] > bounds[1]:
        default = bounds
    with b:
        dates = st.date_input("Observation period", default,
                              min_value=data.Date.min(), max_value=data.Date.max(), format="DD/MM/YYYY")
    if len(cities) < 2 or len(dates) != 2:
        st.info("Select at least two cities and both dates.")
        return
    start, end = map(pd.Timestamp, dates)
    rows = data[data.Date.between(start, end) & data.City.isin(cities)]
    shared = rows.pivot(index="Date", columns="City", values="AQI").reindex(columns=cities).dropna()
    if shared.empty:
        st.warning("No shared AQI dates. Widen the period or remove a city.")
        return
    with panel("Matched AQI trends", f"{len(shared):,} of {(end-start).days+1:,} calendar days shared · All city means use identical dates"):
        view = st.radio("Frequency", ["Monthly", "Daily"], horizontal=True, label_visibility="collapsed")
        plot(viz.trends(shared.resample("MS" if view == "Monthly" else "D").mean()))
    with panel("Matched daily observations", "Summary in AQI points"):
        summary = shared.agg(["count", "mean", "median", "std", "max"]).T
        summary.columns = ["Days", "Mean", "Median", "Std. deviation", "Peak"]
        st.dataframe(summary.astype({"Days": int}).round(2))
        st.download_button("Download matched daily AQI", shared.to_csv(), "matched_aqi.csv", "text/csv")


def statistics():
    heading("Statistical Insights", "Kolkata · Historical observations through 30 September 2019")
    result = table(PHASE2 / "winter_monsoon_test.csv").iloc[0]
    stats = table(PHASE2 / "cycle_summary.csv", index="season")
    metrics(("Winter mean AQI", f"{stats.loc['Winter','mean']:.1f}"),
            ("Monsoon mean AQI", f"{stats.loc['Monsoon','mean']:.1f}"),
            ("Winter excess", f"{result.effect:+.1f}"), ("95% interval", f"{result.low:.0f}–{result.high:.0f}"))
    with panel("How different were winter and monsoon?", f"{result.start} to {result.end} · {result.n} consecutive days"):
        st.write(f"The seasonal regression compares equal mean AQI against a two-sided difference. "
                 f"With {result.lag_days} days of Newey–West adjustment for serial dependence, "
                 f"the Wald statistic was **z = {result.z:.2f}** (p = {result.p_two_sided:.2e}). "
                 f"At α = {result.alpha}, we {'reject' if result.p_two_sided < result.alpha else 'cannot reject'} equal means.")
        st.caption("The model allows short-range dependence and unequal variance. One seasonal cycle cannot establish year-to-year variability or explain the cause.")
    with panel("Pollutant correlations", "10 April 2018 – 30 September 2019 · Hover for paired observation counts"):
        method = st.radio("Method", ["Pearson", "Spearman"], horizontal=True, label_visibility="collapsed")
        plot(viz.heatmap(table(PHASE2 / f"{method.lower()}.csv", index=0),
                         table(PHASE2 / "pair_counts.csv", index=0)))
        st.caption("Pearson measures linear association. Spearman compares ranks. AQI incorporates pollutant measurements, so these same-day associations cannot establish causation or next-day forecast skill.")


def forecast(data):
    heading("AQI Forecast", "Historical demonstration only · Predict the next calendar day from end-of-day observations.")
    model = bundle()
    meta = model["metadata"]
    a, b = st.columns(2)
    city = a.selectbox("Supported city", meta["supported_cities"])
    first = pd.Timestamp(meta["validation_end"])
    last = pd.Timestamp(meta["periods"]["test"]["end"]) - DAY
    date = b.date_input("Forecast origin · end of day", first, min_value=first, max_value=last,
                        format="DD/MM/YYYY")
    origin = pd.Timestamp(date)
    history = data.loc[data.City.eq(city) & data.Date.le(origin)].sort_values("Date")
    recent = history.set_index("Date").AQI.reindex(pd.date_range(origin - 7*DAY, origin))
    if recent.isna().any():
        st.warning("This replay needs measured AQI on the origin and seven preceding days. Choose another date.")
        return
    if data.attrs["sha256"] != meta["data_sha256"]:
        raise ValueError("Cleaned data differs from the trained snapshot. Restore the matching data or retrain.")
    result = predict_from_bundle(history, model, city, origin)
    value = result["predicted_aqi"]
    if not np.isfinite(value) or value < 0:
        st.warning("The saved model returned an invalid AQI. No category is available.")
        return
    target = pd.Timestamp(result["target_date"])
    label, color = viz.category(value)
    st.html(f"""<div style="background:linear-gradient(110deg,#12334a,#0d2437);padding:1.6rem;border-radius:16px;border:1px solid #225263">
    <div class="kicker">PREDICTED AQI &nbsp; / &nbsp; {target:%d %b %Y}</div>
    <div style="display:flex;align-items:center;gap:1.5rem;flex-wrap:wrap">
    <strong style="font-size:3.8rem;letter-spacing:-.05em">{value:.2f}</strong>
    <strong style="border:1px solid {color};color:{color};border-radius:30px;padding:.35rem 1rem">{label}</strong></div>
    {city} &nbsp; · &nbsp; {result['model']} &nbsp; · &nbsp; Observed AQI on {origin:%d %b %Y} was {recent.iloc[-1]:.0f}</div>""")
    with panel("Recent observations and next-day forecast", "Observed values through the selected origin only"):
        plot(viz.replay(history.set_index("Date").AQI.tail(30).asfreq("D"), target, value))
    st.caption("Indian AQI bands use the nearest integer. Good 0–50 · Satisfactory 51–100 · Moderate 101–200 · Poor 201–300 · Very Poor 301–400 · Severe above 400.")
    st.caption("The replay assumes daily readings were available at day end. The archive has no release timestamps. Missing pollutant features use training medians.")


def performance():
    heading("Model Performance", "Kolkata · One-day forecasts evaluated on identical target dates")
    record = training_record()
    hashes = record["artifact_sha256"]
    results = table(REPORTS / "comparison.csv", hashes=hashes)
    validation = results.loc[results.period.eq("validation")].set_index("model")
    selected = validation.MAE.idxmin()
    split = st.radio("Evaluation period", ["Test", "Validation"], horizontal=True).lower()
    if selected != record["selected"]:
        raise ValueError("The validation winner differs from model metadata.")
    pred = table(REPORTS / f"{split}_predictions.csv", ("target_date",), "target_date", hashes=hashes)
    imp = table(REPORTS / "importance.csv", index="feature", hashes=hashes).head(8).iloc[::-1]
    scores = results.loc[results.period.eq(split)].set_index("model")
    key = scores.loc[selected]
    metrics(("MAE", f"{key.MAE:.2f}"), ("RMSE", f"{key.RMSE:.2f}"),
            ("R²", f"{key.R2:.3f}"), ("MAE saved vs persistence", f"{key.improvement_pct:.2f}%"))
    with panel(f"Selected model · {selected}", f"Lowest validation MAE after four expanding CV folds · {int(key.n)} {split} targets"):
        st.dataframe(scores[["MAE","RMSE","R2","improvement_pct"]].rename(
            columns={"R2":"R²","improvement_pct":"MAE reduction (%)"}).round(4))
        st.caption("Lower MAE and RMSE are better. Persistence repeats today’s AQI. The test results do not change the validation selection.")
    with panel("Actual versus predicted AQI"):
        name = st.selectbox("Inspect model", list(scores.index), index=list(scores.index).index(selected))
        plot(viz.trends(pred[["actual", name]].rename(columns={"actual":"Observed", name:"Predicted"})))
    left, right = st.columns(2)
    with left, panel("Residuals", f"{name} · Positive values indicate underprediction"):
        error = pred.actual - pred[name]
        plot(viz.residuals(error))
        st.caption(f"Mean residual {error.mean():+.2f} points · Lag-one correlation {error.autocorr():.3f}")
    learned = validation.drop("Persistence").MAE.idxmin()
    with right, panel("Feature importance", f"{learned} · Increase in validation MAE after shuffling"):
        plot(viz.bars(imp.increase_MAE, horizontal=True, errors=imp.sd))
        st.caption("Error bars show one standard deviation across ten shuffles. Related features can share information.")


def main():
    pages = ["Overview", "Air Quality Analytics", "City Comparison", "Statistical Insights",
             "AQI Forecast", "Model Performance"]
    icons = ["space_dashboard", "monitoring", "location_city", "query_stats", "air", "leaderboard"]
    with st.sidebar:
        st.html("""<div class="brand"><img alt="" width="38" height="38" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzOCIgaGVpZ2h0PSIzOCIgdmlld0JveD0iMCAwIDQwIDQwIj4KICAgICAgICAgIDxyZWN0IHdpZHRoPSI0MCIgaGVpZ2h0PSI0MCIgcng9IjEyIiBmaWxsPSIjMTQzZTQ2Ii8+CiAgICAgICAgICA8cGF0aCBkPSJNNyAxNUgyMmE0IDQgMCAxIDAtNC00TTYgMjFIMzBhMyAzIDAgMSAwLTMtM005IDI3SDIxYTMgMyAwIDEgMS0zIDMiIHN0cm9rZT0iIzUwZTZjYiIgc3Ryb2tlLXdpZHRoPSIyLjUiIGZpbGw9Im5vbmUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgogICAgICAgICAgPC9zdmc+"><div>AirPulse <span style="color:#45dfc6">AI</span></div></div>
          <div class="kicker">WORKSPACE</div>""")
        page = st.radio("Navigation", pages, label_visibility="collapsed",
                        format_func=lambda p: f":material/{icons[pages.index(p)]}:  {p}")
        st.divider()
        st.caption("HISTORICAL ARCHIVE")
        st.markdown("**India · 2015 – July 2020**")
        st.caption("Coverage varies by city. The archive includes missing readings and extreme values. No live monitoring.")
        st.markdown(f"[Rohan Rao · Kaggle ↗]({SOURCE})")
        st.caption("Built by Jeet Prosad Mandal and Ashif Anowar")
    try:
        if page == "Statistical Insights":
            statistics()
        elif page == "Model Performance":
            performance()
        else:
            data = table(DATA, ("Date",))
            if data.empty:
                st.warning("The cleaned dataset contains no observations.")
                return
            {"Overview":overview, "Air Quality Analytics":analytics, "City Comparison":compare,
             "AQI Forecast":forecast}[page](data)
    except FileNotFoundError as exc:
        missing = Path(exc.filename)
        remedy = ("Run Notebook 02 to rebuild the cleaned data." if missing == DATA else
                  "Run Notebook 04 to regenerate the statistical reports." if missing.parent == PHASE2 else
                  "Run python -m src.train to rebuild forecasting artifacts.")
        st.error(f"Missing {missing.name}. {remedy}")
    except (OSError, ValueError, KeyError, IndexError, pd.errors.ParserError) as exc:
        st.error(f"Unable to display this result. Check the project data and saved artifacts. {exc}")


if __name__ == "__main__":
    main()
