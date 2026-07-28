"""The `dispatch` visual identity — one Plotly template used by every figure.

Two rules the rest of the codebase relies on:

1. Nothing sets its own colours. Figures pull from `C` (semantic roles) or
   `SEQ`/`RAMP` (ordered scales). Changing the palette here restyles the whole
   report, which is the point of having this file.
2. Every figure is written twice — an interactive `.html` for reading and a
   static `.png` for embedding in Markdown. `emit()` does both so no caller has
   to remember.

Colour roles are semantic, not decorative: `incident` is reserved for the
injected-delay population and is the only red in the palette, so red on any
chart in this project always means "exogenous incident".
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "reports" / "figures"
HTML = ROOT / "reports" / "interactive"

INK = "#1B2430"
MUTED = "#6B7787"
PAPER = "#FBFAF7"
GRID = "#E4E1DA"

#: Semantic colour roles. Use these, not hex literals.
C = {
    "primary": "#2A6F7F",    # teal — model, fitted values, the "normal" regime
    "accent": "#D98E32",     # amber — emphasis, recovered/true DGP
    "incident": "#C0453B",   # red — RESERVED for injected incidents
    "neutral": "#8A93A0",    # grey — nulls, reference bands, discarded features
    "support": "#5B6C8F",    # slate — secondary series
    "positive": "#4E8A6B",   # green — favourable direction
    "ink": INK,
    "muted": MUTED,
    "grid": GRID,
    "paper": PAPER,
}

#: Ordered categorical scale (bar groups, cluster ids).
SEQ = ["#2A6F7F", "#D98E32", "#5B6C8F", "#4E8A6B", "#C0453B", "#8A93A0"]

#: Continuous ramp for heatmaps — cool (fast) to warm (slow).
RAMP = [
    [0.0, "#2A6F7F"], [0.25, "#7FA9A8"], [0.5, "#EDE6D6"],
    [0.75, "#E0A85C"], [1.0, "#C0453B"],
]

#: Ordered level labels, so every chart sorts conditions the same way.
TRAFFIC_ORDER = ["Low", "Medium", "High"]
WEATHER_ORDER = ["Clear", "Windy", "Rainy", "Foggy", "Snowy"]

FONT = "Inter, Söhne, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
MONO = "SFMono-Regular, Menlo, Consolas, monospace"

dispatch = go.layout.Template()
dispatch.layout = go.Layout(
    font=dict(family=FONT, size=13, color=INK),
    title=dict(font=dict(size=17, color=INK), x=0.0, xanchor="left", pad=dict(b=12)),
    paper_bgcolor=PAPER,
    plot_bgcolor=PAPER,
    colorway=SEQ,
    colorscale=dict(sequential=RAMP),
    margin=dict(l=70, r=32, t=68, b=56),
    xaxis=dict(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID,
               ticks="outside", tickcolor=GRID, ticklen=4,
               title=dict(font=dict(size=12, color=MUTED))),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, zerolinecolor=GRID,
               ticks="outside", tickcolor=GRID, ticklen=4,
               title=dict(font=dict(size=12, color=MUTED))),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0,
                font=dict(size=12), orientation="h",
                yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    hoverlabel=dict(font=dict(family=FONT, size=12), bordercolor=GRID),
)
pio.templates["dispatch"] = dispatch
pio.templates.default = "dispatch"


#: Characters per caption line. Plotly annotations do not wrap on their own and
#: silently overflow the canvas, so captions are wrapped here instead.
_CAPTION_WRAP = 108


def note(fig: go.Figure, text: str) -> go.Figure:
    """Attach a wrapped caption under the plot area.

    Used to state the takeaway on the figure itself, so a reader skimming the
    interactive HTML gets the conclusion without the surrounding Markdown.
    """
    lines = textwrap.wrap(" ".join(text.split()), width=_CAPTION_WRAP)
    fig.add_annotation(
        text="<br>".join(lines), xref="paper", yref="paper", x=0.0, y=-0.16,
        xanchor="left", yanchor="top", showarrow=False,
        font=dict(size=11, color=MUTED), align="left",
    )
    fig.update_layout(margin=dict(b=64 + 18 * len(lines)))
    return fig


def _fit_left_margin(fig: go.Figure) -> None:
    """Widen the left margin to fit the longest categorical y-tick label.

    Plotly does not reserve space for tick text: long category names are simply
    drawn over the canvas edge and clipped in the PNG export. Every horizontal
    bar and error-bar chart here uses full condition names on the y axis, so
    the margin is measured rather than guessed.

    Skipped when the caller has already set an explicit left margin.
    """
    if fig.layout.margin.l not in (None, 70):
        return
    longest = 0
    for trace in fig.data:
        ys = getattr(trace, "y", None)
        if ys is None:
            continue
        longest = max((len(str(v)) for v in ys if isinstance(v, str)),
                      default=longest)
    for key in dir(fig.layout):
        if key.startswith("yaxis"):
            ticktext = getattr(getattr(fig.layout, key), "ticktext", None) or ()
            longest = max((len(str(t)) for t in ticktext), default=longest)
    if longest > 6:
        fig.update_layout(margin=dict(l=min(28 + int(longest * 8.2), 260)))


def emit(fig: go.Figure, name: str, *, width: int = 1000, height: int = 560) -> None:
    """Write one figure to both `reports/interactive/<name>.html` and
    `reports/figures/<name>.png`.

    The PNG keeps the Markdown reports readable on GitHub; the HTML is the
    version worth actually exploring (hover, zoom, legend toggles).
    """
    FIGS.mkdir(parents=True, exist_ok=True)
    HTML.mkdir(parents=True, exist_ok=True)
    _fit_left_margin(fig)
    fig.update_layout(width=width, height=height)
    fig.write_html(
        HTML / f"{name}.html",
        include_plotlyjs="cdn",
        full_html=True,
        config={"displaylogo": False, "responsive": True},
    )
    fig.write_image(FIGS / f"{name}.png", width=width, height=height, scale=2)
    print(f"  wrote {name}.html + {name}.png")
