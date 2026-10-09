"""
plot_style.py — shared, print-safe matplotlib style for paper figures.

Springer prints all figures in black and white; color-only differentiation
between curves (e.g. plain red/blue/orange solid lines) becomes ambiguous in
grayscale. Every curve here gets a distinct (color, linestyle, marker) triple
so methods stay distinguishable even with color removed, and font/line sizes
are large enough to stay legible once LaTeX scales the figure down to
half-textwidth.
"""

METHOD_STYLE = {
    "marginal": dict(color="tab:red", linestyle="-", marker="o", label="Marginal split CP"),
    "mc2": dict(color="tab:blue", linestyle="--", marker="s", label="MC$^2$ (ours)"),
    "imputation_marginal": dict(color="tab:orange", linestyle=":", marker="^",
                                 label="Imputation + marginal CP"),
}


TEXTWIDTH_IN = 4.803149606299212  # llncs \textwidth = 12.2cm, exactly


def apply_paper_style():
    """Print-safe style for figures placed at width=\\textwidth (scale ~1.0), so
    an 8pt rcParam is ~8pt on the printed page -- Springer's stated minimum
    lettering size for figures is 6pt (~2mm cap height)."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "axes.linewidth": 0.8,
        "legend.framealpha": 0.9,
    })


def style_plot(ax, d, x, y, method, **kwargs):
    """ax.plot(d[x], d[y], ...) using METHOD_STYLE for `method`, with any kwargs override."""
    st = dict(METHOD_STYLE[method])
    st.update(kwargs)
    return ax.plot(d[x], d[y], color=st["color"], linestyle=st["linestyle"],
                    marker=st["marker"], label=st["label"])
