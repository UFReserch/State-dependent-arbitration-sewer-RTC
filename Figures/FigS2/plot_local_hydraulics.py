"""2x2 N6 evidence chain, drawn only from verified hydraulic and intervention records."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from panel_layout import *
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent


def topology(ax,contract):
    ax.axis('off')
    ax.text(.5,.5,'Local topology withheld\nConfidential utility data',ha='center',va='center',transform=ax.transAxes,color=GRAY)



def main(private_root):
    global HERE
    private_root=Path(private_root).resolve()
    if private_root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private data and outputs must remain outside this release")
    HERE=private_root
    style();c=json.loads((HERE/'data/figure_contract.json').read_text())
    d=pd.read_csv(HERE/'data/N6_selected_event.csv');local=pd.read_csv(HERE/'data/conditional_interventions.csv')
    fig=plt.figure(figsize=(183/25.4,150/25.4))
    # True 2x2 panel groups; paired hydraulic strips avoid ambiguous dual axes.
    a=fig.add_axes([.055,.565,.425,.34])
    b1=fig.add_axes([.59,.742,.365,.15]);b2=fig.add_axes([.59,.565,.365,.15],sharex=b1)
    c1=fig.add_axes([.095,.273,.375,.15]);c2=fig.add_axes([.095,.096,.375,.15],sharex=c1)
    dd=fig.add_axes([.655,.14,.30,.25])
    heading(fig,.045,.947,'a','Local hydraulic topology')
    heading(fig,.54,.947,'b','Water depth and flooding')
    heading(fig,.045,.475,'c','Inflow, outflow and hydraulic head')
    heading(fig,.54,.475,'d','Conditional actuator interventions')
    topology(a,c)
    methods=[('Auto-RBC',TEAL),('Proposed RTC',NAVY)]
    for method,color in methods:
        x=d[d.method==method];t=x.time_h
        b1.plot(t,x.depth_m,color=color,lw=1.05)
        b2.plot(t,x.flooding_m3s,color=color,lw=1.05)
        c1.plot(t,x.total_inflow_m3s,color=color,lw=1.05)
        c1.plot(t,x.total_outflow_m3s,color=color,lw=1.05,ls=(0,(3,1.8)))
        c2.plot(t,x.upstream_head_m,color=color,lw=.95,ls=(0,(1,1.5)))
        c2.plot(t,x.head_m,color=color,lw=1.05)
        c2.plot(t,x.outfall_head_m,color=color,lw=.95,ls=(0,(4,2)))
    for ax in [b1,b2,c1,c2]:
        lo,hi=float(d.time_h.min()),float(d.time_h.max())
        ax.set_xlim(lo,hi)
        ticks=MaxNLocator(5).tick_values(lo,hi)
        ax.set_xticks([v for v in ticks if lo<=v<=hi])
        ax.yaxis.set_major_locator(MaxNLocator(3));ax.grid(axis='y',color='#E9EDEF',lw=.45,zorder=0)
    b1.set_ylabel('Depth (m)');b1.set_ylim(0,4.7)
    b2.set_ylabel('Flooding (m³/s)');b2.set_ylim(bottom=0)
    c1.set_ylabel('Flow (m³/s)');c1.set_ylim(bottom=0)
    c2.set_ylabel('Head (m)')
    for ax in [b1,c1]:ax.tick_params(axis='x',labelbottom=False)
    for ax in [b2,c2]:ax.set_xlabel('Elapsed simulation time (h)',labelpad=3)
    c1.legend(handles=[Line2D([],[],color=GRAY,lw=1,label='Inflow'),
        Line2D([],[],color=GRAY,lw=1,ls=(0,(3,1.8)),label='Outflow')],
        loc='lower right',bbox_to_anchor=(1,1.015),ncol=2,handlelength=1.7,columnspacing=.8,borderaxespad=0)
    c2.legend(handles=[Line2D([],[],color=GRAY,lw=1,ls=(0,(1,1.5)),label='Upstream'),
        Line2D([],[],color=GRAY,lw=1,label='N6'),
        Line2D([],[],color=GRAY,lw=1,ls=(0,(4,2)),label='Outfall')],
        loc='lower right',bbox_to_anchor=(1,1.005),ncol=3,handlelength=1.5,columnspacing=.7,borderaxespad=0)
    events=['FAD_RP20_D090_R050','T50_D180_chicago','QMR_V14_RP067_D285_chicago']
    labels=['20 yr / 90 min','50 yr / 180 min','67 yr / 285 min']
    for j,(kind,color,offset,marker) in enumerate([('nearest_one',TEAL,-.12,'o'),('nearest_group',NAVY,.12,'D')]):
        for i,e in enumerate(events):
            row=local[(local.event==e)&(local.intervention==kind)].iloc[0];v=row.N6_delta_vs_baseline_m3/1000
            dd.hlines(i+offset,0,v,color=color,lw=1,alpha=.6)
            dd.scatter(v,i+offset,s=20,marker=marker,color=color,zorder=3)
            dd.text(v+2.6,i+offset,f'+{v:.1f}',ha='left',va='center',fontsize=6.1,color=color)
    dd.axvline(0,color=GRAY,lw=.65)
    dd.set(yticks=range(3),yticklabels=labels,ylim=(2.5,-.55),xlim=(0,113),
        xticks=[0,25,50,75,100],xlabel='Change in N6 flood volume (10³ m³)')
    dd.tick_params(axis='y',length=0);dd.spines['left'].set_visible(False)
    dd.legend(handles=[Line2D([],[],color=TEAL,marker='o',ms=4,lw=.8,label='Nearest actuator fixed'),
        Line2D([],[],color=NAVY,marker='D',ms=4,lw=.8,label='Three-actuator group fixed')],
        loc='lower left',bbox_to_anchor=(-.38,1.06),fontsize=6.1,ncol=1,
        borderaxespad=0,handlelength=1.7,labelspacing=.45)
    fig.legend(handles=[Line2D([],[],color=color,lw=1.4,label=method) for method,color in methods],
        loc='upper right',bbox_to_anchor=(.96,.929),ncol=2,columnspacing=1.4,handlelength=2)
    fig.text(.055,.526,'N6 results anonymized; restricted topology is excluded.',fontsize=6,color=GRAY)
    fig.text(.095,.025,'Hydraulic trajectories: 50 yr / 180 min; median baseline flooding-sample count.',fontsize=6.2,color=GRAY)
    return export(fig,HERE,'FigS2')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--private-root',type=Path,required=True)
    print(json.dumps(main(p.parse_args().private_root),indent=2))
