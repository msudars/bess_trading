"""Palette and Plotly templates (PLAN.md section 4).

Categorical colors: fixed 8-slot order, validated light (on #ffffff) and dark (on
#0e1117) with the dataviz palette validator. Dark mode uses the same hues stepped
for the dark surface. Colors follow the entity name, never plot order.
"""

import zlib

import plotly.graph_objects as go
import plotly.io as pio

CATEGORICAL = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
# single-hue blues, near-zero end recedes toward the surface
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQUENTIAL = {"light": BLUES, "dark": BLUES[::-1]}

INK = {"light": "#191919", "dark": "#e7e7e7"}
INK_2 = {"light": "#666666", "dark": "#a3a3a3"}
GRID = {"light": "#e7e7e7", "dark": "#2b2f36"}
AXIS = {"light": "#c2c2c2", "dark": "#4a4f57"}
SURFACE = {"light": "#ffffff", "dark": "#0e1117"}


def color_map(universe, mode: str = "light") -> dict[str, str]:
    """Name -> color. Each name prefers slot crc32(name) % 8; collisions take the next free slot.

    Pass the full set of selectable names (not the filtered selection) so a series keeps
    its color when filters change. Names are resolved in sorted order, so the result is
    deterministic. ponytail: beyond 8 names, slots repeat; fold extras into small multiples.
    """
    pal = CATEGORICAL[mode]
    taken: dict[int, str] = {}
    out = {}
    for name in sorted(set(universe)):
        slot = zlib.crc32(name.encode()) % len(pal)
        for i in range(len(pal)):
            if (slot + i) % len(pal) not in taken:
                slot = (slot + i) % len(pal)
                break
        taken[slot] = name
        out[name] = pal[slot]
    return out


def _template(mode: str) -> go.layout.Template:
    axis = dict(
        gridcolor=GRID[mode], linecolor=AXIS[mode], zerolinecolor=AXIS[mode],
        tickcolor=AXIS[mode], title_font_color=INK_2[mode], tickfont_color=INK_2[mode],
        showline=True, gridwidth=1, automargin=True,
    )  # fmt: skip
    return go.layout.Template(
        layout=dict(
            font=dict(color=INK[mode], size=13),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            colorway=CATEGORICAL[mode],
            xaxis=axis,
            yaxis=axis,
            hovermode="closest",
            hoverlabel=dict(font_color=INK[mode], bgcolor=SURFACE[mode], bordercolor=AXIS[mode]),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""),
            margin=dict(l=10, r=10, t=72, b=10),
            title=dict(x=0, xanchor="left", yref="container", y=0.98, yanchor="top", font=dict(size=15)),
            colorscale=dict(sequential=SEQUENTIAL[mode]),
        ),
        data=dict(scatter=[go.Scatter(line=dict(width=2), marker=dict(size=9))]),
    )


for _m in ("light", "dark"):
    pio.templates[f"bess_{_m}"] = _template(_m)
