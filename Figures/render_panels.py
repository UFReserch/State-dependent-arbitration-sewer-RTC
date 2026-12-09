"""Run original numerical figure code with publication numbering and vector export."""
from pathlib import Path
import importlib.util,json,sys
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from plotting_utils import export

def vector_imshow(ax,values,**kwargs):
    values=np.ma.asarray(values);kwargs.pop('interpolation',None)
    aspect=kwargs.pop('aspect',None);origin=kwargs.pop('origin','upper')
    if kwargs.pop('extent',None) is not None:raise ValueError('Unexpected matrix extent')
    ny,nx=values.shape
    mesh=ax.pcolormesh(np.arange(nx+1)-.5,np.arange(ny+1)-.5,values,shading='flat',rasterized=False,**kwargs)
    ax.set_xlim(-.5,nx-.5);ax.set_ylim((ny-.5,-.5) if origin=='upper' else (-.5,ny-.5))
    if aspect is not None:ax.set_aspect(aspect)
    return mesh

def render(number):
    folder=Path(__file__).resolve().parent/f'Fig{number}'
    source=folder/{5:'candidate_arbitration_panels.py',7:'hydraulic_utilization_panels.py'}[number]
    spec=importlib.util.spec_from_file_location(f'figure_{number}_native',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    captured=[]
    def capture(fig,*a,**kw):
        if not captured:captured.append(fig)
    with patch.object(Figure,'savefig',capture),patch.object(Axes,'imshow',vector_imshow):
        old=sys.argv;sys.argv=[str(source),'--data-dir',str(folder/'data'),'--out-dir',str(folder),'--dpi','220']
        try:module.main()
        finally:sys.argv=old
    if len(captured)!=1:raise RuntimeError('One figure expected')
    FigureCanvasAgg(captured[0])
    if number==5:
        from scatter_bounds import bake_panel_b
        bake_panel_b(captured[0])
    native=number-2
    for p in folder.glob(f'Fig{native}_*'):
        if p.is_file():p.replace(folder/(f'Fig{number}'+p.name[len(f'Fig{native}'):]))
    export(captured[0],folder,f'Fig{number}')
    package=folder.parents[1]
    def relative(v):
        if isinstance(v,dict):return {k:relative(x) for k,x in v.items()}
        if isinstance(v,list):return [relative(x) for x in v]
        if isinstance(v,str) and v.startswith(str(package)):
            return str(Path(v).relative_to(package)).replace('\\','/')
        return v
    for p in folder.glob('*.json'):
        p.write_text(json.dumps(relative(json.loads(p.read_text(encoding='utf-8'))),indent=2)+'\n',encoding='utf-8')
