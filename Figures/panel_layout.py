"""Arial, editable vector export and on-canvas checks for both supplementary figures."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
try:
    import matplotlib
except ModuleNotFoundError:
    raise ImportError('Install the plotting dependencies from requirements.txt')
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text

NAVY='#2B4F6E'
TEAL='#6B949F'
RUST='#AD7158'
GRAY='#768087'
PALE='#EDF3F5'


def style():
    font_manager.findfont('Arial',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Arial','font.size':7,'axes.labelsize':7,
        'axes.titlesize':7.5,'xtick.labelsize':6.4,'ytick.labelsize':6.4,
        'legend.fontsize':6.1,'axes.linewidth':.65,'axes.spines.top':False,
        'axes.spines.right':False,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,
        'svg.fonttype':'none','pdf.fonttype':42,'text.color':'#242A2D',
        'axes.labelcolor':'#242A2D','figure.facecolor':'white',
        'savefig.facecolor':'white','svg.hashsalt':'WR121146-Supplement-20261209'})


def heading(fig,x,y,letter,title):
    fig.text(x,y,letter,fontsize=9,weight='bold',va='baseline')
    fig.text(x+.038,y,title,fontsize=7.8,va='baseline')


def export(fig,folder,name):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[]
    for t in fig.findobj(match=Text):
        if t.get_visible() and t.get_text().strip():
            bb=t.get_window_extent(renderer)
            if bb.width and bb.height and (bb.x0 < -1 or bb.y0 < -1 or
                bb.x1 > fig.bbox.width+1 or bb.y1 > fig.bbox.height+1):
                outside.append(t.get_text())
    if outside:raise RuntimeError('Text outside figure: '+repr(outside))
    for a in fig.axes:
        for c in a.collections:c.set_rasterized(False)
    folder=Path(folder)
    fig.savefig(folder/(name+'.svg'),metadata={'Date':None})
    fig.savefig(folder/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(folder/(name+'.png'),dpi=600)
    fig.savefig(folder/(name+'_preview.png'),dpi=180)
    root=ET.parse(folder/(name+'.svg')).getroot();ns={'s':'http://www.w3.org/2000/svg'}
    qa=dict(outside_canvas_text=outside,editable_svg_text_count=len(root.findall('.//s:text',ns)),
        embedded_raster_images=len(root.findall('.//s:image',ns)),width_mm=fig.get_figwidth()*25.4,
        height_mm=fig.get_figheight()*25.4,font='Arial',data_synthetic=False)
    assert qa['embedded_raster_images']==0 and qa['editable_svg_text_count']>0
    (folder/(name+'_EXPORT_QA.json')).write_text(json.dumps(qa,indent=2)+'\n',encoding='utf-8')
    plt.close(fig)
    return qa
