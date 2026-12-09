"""Shared scientific-figure style, deterministic export and provenance checks."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text

BLUE = '#2B4F6E'
MID = '#5B7F95'
PALE = '#B3CDD6'
RUST = '#AE684D'
GRAY = '#737B80'


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
        'xtick.labelsize': 6.3, 'ytick.labelsize': 6.3, 'legend.fontsize': 6.3,
        'axes.linewidth': .65, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'text.color': '#242424', 'axes.labelcolor': '#242424',
        'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'svg.hashsalt': 'WR121146-publication-20261207',
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    })


def tag(ax, letter, title):
    ax.set_title(title, loc='left', pad=12)
    ax.text(-.12, 1.075, letter, transform=ax.transAxes,
            weight='bold', fontsize=8, va='bottom')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(fig, folder, name):
    """Keep fixed physical dimensions; fail on visible labels outside the page."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Matplotlib automatically rasterizes long colourbar meshes; retain vector cells.
    for ax in fig.axes:
        for collection in ax.collections:
            collection.set_rasterized(False)
    plt.rcParams['svg.hashsalt'] = 'WR121146-publication-20261207'
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for text in fig.findobj(match=Text):
        if text.get_visible() and text.get_text().strip():
            b = text.get_window_extent(renderer)
            if b.width and b.height and (b.x0 < -1 or b.y0 < -1 or
                    b.x1 > fig.bbox.width+1 or b.y1 > fig.bbox.height+1):
                outside.append(text.get_text())
    if outside:
        raise RuntimeError(f'Visible text outside canvas: {outside}')
    fig.savefig(folder / f'{name}.svg', metadata={'Date': None})
    fig.savefig(folder / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(folder / f'{name}.png', dpi=220)
    root = ET.parse(folder / f'{name}.svg').getroot()
    ns = {'s': 'http://www.w3.org/2000/svg'}
    qa = {'outside_canvas_text': outside, 'width_mm': fig.get_figwidth()*25.4,
          'height_mm': fig.get_figheight()*25.4,
          'editable_svg_text_count': len(root.findall('.//s:text', ns)),
          'embedded_raster_images': len(root.findall('.//s:image', ns))}
    assert qa['editable_svg_text_count'] > 0
    assert qa['embedded_raster_images'] == 0, 'Use vector cells, not raster heatmaps.'
    (folder / f'{name}_export_QA.json').write_text(json.dumps(qa, indent=2), encoding='utf-8')
    plt.close(fig)
    return qa


def metadata(folder, values):
    folder = Path(folder)
    values.update({'backend': 'Python/Matplotlib', 'quantile_method': 'linear',
                   'data_sha256': {p.name: sha(p) for p in sorted((folder/'data').glob('*')) if p.is_file()},
                   'script_sha256': sha(next(folder.glob('plot_*.py'))),
                   'synthetic_data': False, 'new_SWMM_runs': 0})
    (folder/'metadata.json').write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding='utf-8')
