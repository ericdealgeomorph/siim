"""The landscape figure of docs/getting_started/first_2d_run.md.

The 2D page is not executed at docs-build time (a landscape run would slow the
build), so its figure is a committed PNG made by running the page's example.
Rerun this whenever that example changes.

Run from the repo root:
    python docs/figures/make_first_2d_run_figure.py
Writes first_2d_run_landscape.png next to this script.
"""
import pathlib
import sys

import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # this checkout's siim, not an installed one
from siim.siim2d import siim as siim2d

OUT = pathlib.Path(__file__).parent


def main():
    # The page's example, verbatim but for the progress bar.
    m = siim2d({'zELA': 1000, 'nx': 81, 'ny': 81, 'Lx': 2e4, 'Ly': 2e4,
                'T': 5e5, 'nt': 251, 'seed': 0, 'progress_bar': False})
    m.run()
    fig, ax = m.plot.landscape()
    fig.savefig(OUT / 'first_2d_run_landscape.png', dpi=64, bbox_inches='tight')
    print('wrote', OUT / 'first_2d_run_landscape.png')


if __name__ == '__main__':
    main()
