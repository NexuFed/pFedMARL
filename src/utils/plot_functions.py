import itertools
import logging
import os
import subprocess
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# import tikzplotlib

logger = logging.getLogger(__name__)

red = np.array((198, 77, 50), dtype=float) * (1 / 255)
green = np.array((148, 193, 27), dtype=float) * (1 / 255)
blue = np.array((0, 53, 96), dtype=float) * (1 / 255)
orange = np.array((228, 136, 65), dtype=float) * (1 / 255)
gray = np.array((221, 221, 221), dtype=float) * (1 / 255)

export_pgf = False
export_tikz = True
show_title = False
export_ps_tex = True

if export_pgf:
    matplotlib.use("pgf")
    matplotlib.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "font.family": "serif",
            "text.usetex": True,
            "pgf.rcfonts": False,
        }
    )
else:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "svg.fonttype": "none",
        }
    )


def export_plot(
    figname: str,
    fig: matplotlib.figure.Figure,
    directory,
    export_pgf=False,
    export_tikz=False,
    export_pdf_tex=True,
    export_eps_tex=True,
):
    """Exports a figure to a file, especially for tikz to use in a paper.

    Args:
        figname (str): Name of the figure to be used in the filename.
        fig (matplotlib.figure.Figure): Figure to be exported.
        directory (str): Directory to save the figure export.
        export_pgf (bool, optional): Saves the figure as a pgf file. Defaults to False.
        export_tikz (bool, optional): Saves the figure as a tikz file. Defaults to False.
        export_pdf_tex (bool, optional): Saves the figure as a pdf with pdf_tex file. Defaults to True.
        export_ps_tex (bool, optional): Saves the figure as a eps with eps_tex file. Defaults to True.

    Returns:
        _type_: _description_

    Example usage:
        \\documentclass{article}
        \\usepackage[utf8]{inputenc}

        \\usepackage{xcolor}
        \\usepackage{transparent}
        \\usepackage{graphicx}
        \\usepackage{tikz,pgfplots,pgfkeys}
        \\usepackage{import}

        \\title{TikZ Plot}
        \\author{Rene Glitza}
        \\date{January 2023}

        \\begin{document}

        \\maketitle

        \\section{Introduction}

        \\begin{figure}[t]
            \\centering
            % \\resizebox{\\textwidth}{!}{%
                \\def\\svgwidth{\\columnwidth}
                \\import{figs/svg}{image.pdf_tex}
            % }
            \\caption{Image description.}
            \\label{fig:image}
        \\end{figure}

        \\end{document}
    """

    os.makedirs(directory, exist_ok=True)

    filename = "%s/%s.png" % (directory, figname)
    fig.savefig(filename, dpi=fig.dpi, bbox_inches="tight")

    if export_pgf:
        filename = "%s/%s.pgf" % (directory, figname)
        fig.savefig(filename, dpi=fig.dpi, bbox_inches="tight")

    if export_tikz:
        filename = "%s/%s.tex" % (directory, figname)
        # tikzplotlib.save(filename)

    if export_pdf_tex:
        matplotlib.rcParams.update(
            {
                "text.usetex": False,
                "svg.fonttype": "none",
            }
        )
        filename = "%s/%s.svg" % (directory, figname)
        fig.savefig(filename, dpi=fig.dpi, bbox_inches="tight")

        time.sleep(0.25)

        directory = os.path.abspath(directory)
        # subprocess.run(['inkscape', '-D', '-z', "--export-latex", f"--file={directory}/{figname}.svg", f"--export-pdf={directory}/{figname}.pdf"])
        # inkscape -D --export-latex --file="output/2d_rir.svg" --export-pdf="output/2d_rir.pdf"
        subprocess.run(
            [
                # 'xvfb-run', '-a',  # -a option tries to find a free display number automatically
                "inkscape",
                "--batch-process",  # Add this option to prevent Inkscape from opening a GUI window
                f"{directory}/{figname}.svg",
                "--export-type=pdf",
                "--export-latex",
                f"--export-filename={directory}/{figname}.pdf",
            ]
        )

    # For LaTeX
    if export_eps_tex:
        filename = "%s/%s.svg" % (directory, figname)
        fig.savefig(filename, dpi=fig.dpi, bbox_inches="tight")

        time.sleep(0.25)

        directory = os.path.abspath(directory)
        # subprocess.run(['inkscape', '-D', '-z', "--export-latex", f"--file={directory}/{figname}.svg", f"--export-pdf={directory}/{figname}.eps"])
        subprocess.run(
            [
                # 'xvfb-run', '-a',  # -a option tries to find a free display number automatically
                "inkscape",
                "--batch-process",  # Add this option to prevent Inkscape from opening a GUI window
                f"{directory}/{figname}.svg",
                "--export-type=eps",  # Specify EPS export type
                "--export-latex",  # Keep if you need LaTeX output, remove otherwise
                f"--export-filename={directory}/{figname}.eps",  # Specify the output EPS file
            ],
            check=True,
        )  # Add check=True to raise an exception if Inkscape encounters an error


def plot_matrix(
    cm: pd.DataFrame,
    fig: matplotlib.figure.Figure = None,
    tick_mark_names: list[int] = None,
    title="Normalized cosine similarity matrix",
    show_axis_tiks=True,
) -> matplotlib.figure.Figure:
    """Plot a matrix with normalization

    Args:
        cm (np.ndarray): Numpy array with data
        fig (matplotlib.figure.Figure, optional): Figure to use. Defaults to None.

    Returns:
        matplotlib.figure.Figure: Resulting figure
    """
    if fig == None:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
    else:
        ax = plt.gca()

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    if show_axis_tiks == True:
        cax = fig.add_axes(
            [
                ax.get_position().x1 + 0.05,
                ax.get_position().y0 + 0.05,
                0.02,
                ax.get_position().height,
            ]
        )
    else:
        cax = fig.add_axes(
            [
                ax.get_position().x1 + 0.1,
                ax.get_position().y0 - 0.05,
                0.02,
                ax.get_position().height + 0.1,
            ]
        )
    fig.colorbar(im, cax=cax)

    tick_marks = np.arange(cm.shape[0])
    ax.set_xticks(tick_marks, tick_marks, rotation=45)
    ax.set_yticks(tick_marks, tick_marks)
    ax.set_xticklabels(tick_mark_names)
    ax.set_yticklabels(tick_mark_names)

    # Normalize the confusion matrix.
    cm = np.around((cm - cm.min()) / (cm.max() - cm.min()), decimals=2)

    # Use white text if squares are dark; otherwise black.
    threshold = cm.max() / 2.0

    if cm.shape[0] <= 10:
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, cm[i, j], horizontalalignment="center", color=color)

    ax.set_xlabel("Client ID")
    ax.set_ylabel("Client ID")

    if show_axis_tiks == False:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        ax.axis("off")

    plt.tight_layout()

    return fig
