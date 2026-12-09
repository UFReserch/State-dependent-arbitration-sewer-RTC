"""Fig. 4: paired event-level mitigation and incremental benefit, two panels.

Use original submitted Panel12 endpoints. PFOO remains an offline best-found
reference, not a certified optimum. No aggregate-gain panel is drawn.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
from plotting_utils import style,export,metadata,BLUE,MID,PALE,GRAY
HERE=Path(__file__).resolve().parent


def main():
    style()
    font=font_manager.findfont(font_manager.FontProperties(family='Arial'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'Arial','font.sans-serif':['Arial'],
                         'font.size':7,'axes.labelsize':7,'xtick.labelsize':6.4,'ytick.labelsize':6.4})
    d=pd.read_csv(HERE/'data/event_flood_volumes.csv')
    assert len(d)==12
    cols=['proposed_v30','matched_auto_rbc','matched_efd','pfoo_tfv_m3']
    for col in cols:
        d[col+'_reduction_pct']=100*(d.matched_internal_rtc-d[col])/d.matched_internal_rtc
    total=d[['matched_internal_rtc','proposed_v30','matched_auto_rbc','matched_efd','pfoo_tfv_m3']].sum()

    fig=plt.figure(figsize=(183/25.4,108/25.4))
    a=fig.add_axes([.15,.18,.46,.61])
    b=fig.add_axes([.695,.18,.27,.61],sharey=a)
    y=np.arange(12)
    # Keep the rainfall ordering identical in both panels; no sorting by benefit.
    labels=[f'{x.return_period_year:g} yr / {x.duration_minutes:g} min' for x in d.itertuples()]
    for ax in [a,b]:
        for yi in y: ax.axhline(yi,color='#EEF1F3',lw=.45,zorder=0)
        ax.set_ylim(11.6,-.6)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0)
    a.axvline(0,color=GRAY,ls=(0,(3,2.5)),lw=.8,zorder=1)
    # The connector encodes the paired online-strategy comparison, not uncertainty.
    for i in y:
        a.plot([d.loc[i,'matched_auto_rbc_reduction_pct'],d.loc[i,'proposed_v30_reduction_pct']],
               [i,i],color='#9FB6C5',lw=1.15,zorder=2)
    # Every strategy uses the exact event row. A larger transparent offline
    # diamond keeps nearby online markers visible without moving data points.
    specs=[('pfoo_tfv_m3','#6F8392','D',46,3),
           ('matched_efd','#9AAEBB','^',24,4),
           ('matched_auto_rbc',MID,'s',23,4),
           ('proposed_v30',BLUE,'o',24,5)]
    display_rows=[]
    for col,color,marker,size,z in specs:
        a.scatter(d[col+'_reduction_pct'],y,s=size,marker=marker,
                  facecolors='none' if marker=='D' else color,
                  edgecolors=color if marker=='D' else 'white',lw=.8 if marker=='D' else .45,zorder=z)
        display_rows.extend({'event_id':event,'strategy':col,'event_row':int(row),
                             'tfv_reduction_pct':float(value)}
                            for event,row,value in zip(d.event_id,y,d[col+'_reduction_pct']))
    a.set(yticks=y,yticklabels=labels,xlim=(-6,33),xticks=[-5,0,10,20,30],
          xlabel='TFV reduction relative to Internal RTC (%)')

    avoided=(d.matched_auto_rbc-d.proposed_v30)/1000
    relative=100*(d.matched_auto_rbc-d.proposed_v30)/d.matched_auto_rbc
    assert (avoided>0).all()
    b.hlines(y,0,avoided,color='#B9CDD8',lw=1.55,zorder=2)
    b.scatter(avoided,y,color=BLUE,s=27,edgecolor='white',lw=.5,zorder=3)
    for yi,x,pct in zip(y,avoided,relative):
        b.text(x+8,yi,f'{pct:.2f}%',va='center',fontsize=6.2,color=BLUE)
    b.set_xlim(0,230)
    b.set_xticks([0,50,100,150,200])
    b.set_xlabel('Additional TFV avoided\nrelative to Auto-RBC (10³ m³)',linespacing=1.35)
    b.tick_params(axis='y',labelleft=False)
    for ax,letter,title in [(a,'a','Event-wise flood mitigation'),(b,'b','Additional mitigation')]:
        ax.set_title(title,loc='left',fontsize=7.2,pad=12)
        pos=ax.get_position()
        fig.text(pos.x0-.043,pos.y1+.034,letter,fontsize=8,weight='bold',va='bottom')

    online=[Line2D([],[],ls='',marker='o',markersize=4,color=BLUE,label='Proposed RTC'),
            Line2D([],[],ls='',marker='s',markersize=3.8,color=MID,label='Auto-RBC'),
            Line2D([],[],ls='',marker='^',markersize=4,color='#9AAEBB',label='EFD'),
            Line2D([],[],ls=(0,(3,2.5)),lw=.8,color=GRAY,label='Internal RTC reference')]
    fig.legend(handles=online,loc='upper left',bbox_to_anchor=(.145,.985),ncol=4,fontsize=6.4,
               handletextpad=.4,handlelength=1.5,columnspacing=1.9,borderaxespad=0)
    fig.legend(handles=[Line2D([],[],ls='',marker='D',markersize=5,markerfacecolor='none',
                       markeredgecolor='#6F8392',label='PFOO (offline best-found benchmark)')],
               loc='upper left',bbox_to_anchor=(.145,.922),fontsize=6.4,handletextpad=.4,borderaxespad=0)
    d['additional_tfv_avoided_1000m3']=avoided
    d['additional_reduction_vs_auto_pct']=relative
    d.to_csv(HERE/'event_flood_volumes.csv',index=False)
    d[['event_id','proposed_v30','matched_auto_rbc','matched_efd','matched_internal_rtc','pfoo_tfv_m3']+
      [col+'_reduction_pct' for col in cols]].to_csv(HERE/'source_data_a.csv',index=False)
    d[['event_id','additional_tfv_avoided_1000m3','additional_reduction_vs_auto_pct']].to_csv(HERE/'source_data_b.csv',index=False)
    pd.DataFrame(display_rows).to_csv(HERE/'source_data_a_display.csv',index=False)
    gain=total.matched_internal_rtc-total.pfoo_tfv_m3
    capture=100*(total.matched_internal_rtc-total.proposed_v30)/gain
    qa=export(fig,HERE,'Fig4')
    metadata(HERE,{'claim':'The proposed RTC consistently improves TFV across the original panel and adds relief beyond Auto-RBC.',
        'archetype':'two aligned event-level comparison panels with a shared rainfall axis',
        'cohort':'Original submitted Panel12, not matched supplementary reruns.',
        'panel_a':'Strategy-level points; line segments connect Auto-RBC and Proposed within the same event. PFOO remains an open offline-reference marker.',
        'panel_b':'Paired additional volume avoided by Proposed vs Auto-RBC; adjacent percentages use that event Auto-RBC TFV as denominator.',
        'vertical_offsets':'None. All four strategy markers and both connector endpoints have exactly the event row coordinate.',
        'overlap_handling':'Larger transparent PFOO diamonds behind the filled online-strategy symbols; no x or y nudging.',
        'event_order':'Original ascending return-period and duration order, unchanged.',
        'font_family':'Arial','resolved_font_file':Path(font).name,'totals_m3':total.to_dict(),
        'proposed_gain_capture_pct_for_text_only':capture,
        'offline_caveat':'Finite-budget best found; not a certified global optimum or isolated candidate-space loss.',
        'removed_panel':'Aggregate gain-capture panel c; its numerical evidence is retained for manuscript text.',
        'visual_reference':'Weissgerber et al. (2015), doi:10.1371/journal.pbio.1002128: retain individual paired observations.',
        'export':qa})

if __name__=='__main__':main()
