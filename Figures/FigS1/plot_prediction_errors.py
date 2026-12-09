"""Measured prediction-versus-SWMM scatter; no fitted lines or synthetic points."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from panel_layout import *
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent


def panel(ax,frame,summary,gid):
    x=frame.realized_delta_tfv_m3.to_numpy()/1000
    y=frame.predicted_delta_tfv_m3.to_numpy()/1000
    low=min(float(x.min()),float(y.min()),0);high=max(float(x.max()),float(y.max()),0)
    span=high-low;low-=.065*span;high+=.065*span
    ax.set(xlim=(low,high),ylim=(low,high),aspect='equal')
    # Pale off-sign quadrants preserve the full untransformed data range.
    for xx,yy,ww,hh in [(low,0,-low,high),(0,low,high,-low)]:
        ax.add_patch(Rectangle((xx,yy),ww,hh,facecolor='#F8F0EB',edgecolor='none',zorder=0))
    ax.axhline(0,color='#B3BDC2',lw=.65,zorder=1)
    ax.axvline(0,color='#B3BDC2',lw=.65,zorder=1)
    ax.plot([low,high],[low,high],ls=(0,(4,3)),color=GRAY,lw=.8,zorder=2)
    points=ax.scatter(x,y,s=19,facecolor=NAVY,alpha=.73,edgecolor='white',linewidth=.35,zorder=3)
    points.set_gid(gid)
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel('Realized ΔTFV (10³ m³)')
    ax.set_ylabel('Predicted ΔTFV (10³ m³)')
    ax.text(.97,.04,'1:1',transform=ax.transAxes,ha='right',color=GRAY,fontsize=6.4)
    assert len(ax.collections[0].get_offsets())==summary['n']


def main():
    style()
    a=pd.read_csv(HERE/'data/action_effect_pairs.csv')
    b=pd.read_csv(HERE/'data'/'candidate_return_pairs.csv')
    def metric(frame):
        x=frame.realized_delta_tfv_m3.to_numpy();y=frame.predicted_delta_tfv_m3.to_numpy()
        return dict(n=len(x),mae_m3=float(np.mean(abs(y-x))),bias_m3=float(np.mean(y-x)),
                    sign_accuracy=float(np.mean((y<0)==(x<-1))))
    s={'action_effect':metric(a),'candidate_return_new_rainfall':metric(b)}
    bs=s['candidate_return_new_rainfall']
    fig=plt.figure(figsize=(183/25.4,116/25.4))
    ax=fig.add_axes([.10,.20,.345,.544]);bx=fig.add_axes([.595,.20,.345,.544])
    panel(ax,a,s['action_effect'],'action_effect_pairs');panel(bx,b,bs,'candidate_return_pairs')
    heading(fig,.055,.938,'a','Action-effect predictions')
    heading(fig,.55,.938,'b','Candidate-return predictions')
    fig.text(.10,.865,'Diagnostic12 · 40 candidates · 12 shared states',fontsize=6.7,color=GRAY)
    fig.text(.595,.865,'New rainfall · 90 candidates · 24 shared states',fontsize=6.7,color=GRAY)
    for xx,ss in [(.10,s['action_effect']),(.595,bs)]:
        fig.text(xx,.817,f"MAE {ss['mae_m3']/1000:.2f} · Bias {ss['bias_m3']/1000:+.2f} (10³ m³)",fontsize=6.7)
        fig.text(xx,.775,f"Sign accuracy {ss['sign_accuracy']:.1%}",fontsize=6.7)
    fig.text(.10,.075,'Negative ΔTFV indicates less flooding than the paired HOLD branch.',fontsize=6.5,color=GRAY)
    fig.text(.10,.035,'Shaded quadrants indicate disagreement between predicted and realized benefit.',fontsize=6.5,color=GRAY)
    name='FigS1'
    return export(fig,HERE,name)


if __name__=='__main__':print(json.dumps(main(),indent=2))
