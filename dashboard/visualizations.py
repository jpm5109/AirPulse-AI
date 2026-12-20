"""Plotly figures for the historical AirPulse archive."""

import plotly.graph_objects as go

TEAL = "#63E5E2"
BLUE = "#78A9FF"
AMBER = "#FFB660"
COLORS = [TEAL, AMBER, BLUE, "#F583B3", "#B699FC", "#D6E878"]
BANDS = [
    (50, "Good", "#42CB86"),
    (100, "Satisfactory", "#A2DA63"),
    (200, "Moderate", "#F8CE55"),
    (300, "Poor", "#FF944A"),
    (400, "Very Poor", "#FF616B"),
    (float("inf"), "Severe", "#D14365"),
]


def category(aqi):
    """Apply Indian AQI thresholds to the rounded index, including the upper tail."""
    return next((label, color) for limit, label, color in BANDS if int(aqi + .5) <= limit)


def layout(fig, height=300, ylabel=None):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=4, r=12, t=12, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="AirPulse Inter, system-ui, sans-serif", size=12, color="#D5E4FC"),
        hoverlabel=dict(bgcolor="#142940", font_color="white"),
        legend=dict(orientation="h", y=1.03, x=0, yanchor="bottom"),
        colorway=COLORS, bargap=.28,
    )
    fig.update_xaxes(showgrid=False, automargin=True, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(212,230,255,.13)", automargin=True, title=ylabel, zeroline=False)
    return fig


def trends(frame, ylabel="AQI", height=310, area=False):
    fig = go.Figure()
    for i, name in enumerate(frame):
        fig.add_scatter(
            name=name, x=frame.index, y=frame[name], connectgaps=False,
            mode="lines+markers" if len(frame) < 36 else "lines",
            marker_size=5, line=dict(width=2.3, color=COLORS[i % len(COLORS)]),
            fill="tozeroy" if area and i == 0 else None, fillcolor="rgba(83,214,252,.16)",
            hovertemplate="%{y:.1f}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(hovermode="x unified", showlegend=len(frame.columns) > 1)
    fig.update_yaxes(rangemode="tozero")
    return layout(fig, height, ylabel)


def distribution(buckets):
    labels = [label for _, label, _ in BANDS]
    counts = buckets.value_counts().reindex(labels, fill_value=0)
    fig = go.Figure(go.Pie(labels=labels, values=counts, hole=.73, sort=False,
                           direction="clockwise", textinfo="none",
                           marker=dict(colors=[c for _, _, c in BANDS], line_width=2,
                                       line_color="#102036"),
                           hovertemplate="%{label} · %{value:,} days (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{counts.sum():,}</b><br>classified", showarrow=False,
                       font_size=16, font_color="#E5F0FF")
    fig.update_layout(showlegend=False)
    return layout(fig, 176)


def bars(values, horizontal=False, errors=None):
    style = dict(marker_color=TEAL, hovertemplate="%{y} · %{x}<extra></extra>")
    if horizontal:
        trace = go.Bar(x=values, y=values.index, orientation="h", **style,
                       error_x=None if errors is None else dict(array=errors, color="#AEC4D9"))
    else:
        trace = go.Bar(x=values.index, y=values, text=values.round(1), textposition="auto",
                       marker_color=TEAL, hovertemplate="%{x} · %{y:.2f}<extra></extra>")
    return layout(go.Figure(trace), 300)


def heatmap(matrix, counts):
    fig = go.Figure(go.Heatmap(
        x=matrix.columns, y=matrix.index, z=matrix.values, zmin=-1, zmax=1,
        colorscale=[[0, "#CA6641"], [.5, "#172941"], [1, "#068A82"]],
        texttemplate="%{z:.2f}", textfont=dict(color="white", size=11),
        customdata=counts.loc[matrix.index, matrix.columns].values,
        hovertemplate="%{x} × %{y}<br>Coefficient %{z:.3f}<br>%{customdata} paired days<extra></extra>",
        xgap=2, ygap=2, colorbar=dict(thickness=10)))
    fig.update_yaxes(autorange="reversed")
    return layout(fig, 495)


def replay(history, target, value):
    fig = trends(history.rename("Observed").to_frame())
    fig.add_scatter(x=[history.index[-1], target], y=[history.iloc[-1], value],
                    name="Forecast", line=dict(color=AMBER, dash="dot"),
                    marker=dict(symbol="diamond", size=[0, 12]), mode="lines+markers")
    fig.update_layout(showlegend=True)
    return fig


def residuals(errors):
    fig = go.Figure(go.Bar(x=errors.index, y=errors,
                           marker_color=[TEAL if n >= 0 else AMBER for n in errors],
                           hovertemplate="%{x|%d %b %Y} · %{y:+.1f}<extra></extra>"))
    return layout(fig, 290, "AQI points")


def histogram(values):
    return layout(go.Figure(go.Histogram(x=values, nbinsx=35, marker_color=TEAL))
                  .update_xaxes(title="AQI (points)"), 300, "Days")
