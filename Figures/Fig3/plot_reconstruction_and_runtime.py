"""Fig. 3: reconstruction across rainfall groups, critical locations and online time.

All points are real observations. Categorical displacement is deterministic and
does not alter NSE, RMSE or latency. Boxes use Q25/Q50/Q75, whiskers P5/P95.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
from plotting_utils import style,export,metadata,BLUE,MID,PALE,GRAY

HERE=Path(__file__).resolve().parent


def spread(values,width=.17):
    """Quasi-uniform categorical displacement in 0.025-s bands; no sampling."""
    values=np.asarray(values)
    bands=np.floor(values/.025).astype(int)
    offsets=np.zeros(len(values))
    for band in np.unique(bands):
        idx=np.flatnonzero(bands==band)
        # Only the categorical coordinate changes; golden-ratio phases avoid bands.
        idx=idx[np.argsort(values[idx],kind='stable')]
        phase=(np.arange(len(idx))*.6180339887498949+band*.3819660112501051)%1
        offsets[idx]=2*width*(phase-.5) if len(idx)>1 else 0
    return offsets


def main():
    style()
    arial_path=font_manager.findfont(font_manager.FontProperties(family='Arial'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'Arial','font.sans-serif':['Arial'],
                        'font.size':7,'axes.labelsize':7,'axes.titlesize':7,
                        'xtick.labelsize':6.3,'ytick.labelsize':6.3})
    e=pd.read_csv(HERE/'data/water_depth_nse.csv')
    e['rp']=e.rainfall_group.str.extract(r'T(\d+)').astype(int)
    e['duration']=e.rainfall_group.str.extract(r'_D(\d+)').astype(int)
    e=e.sort_values(['rp','duration'])
    s=pd.read_csv(HERE/'data/water_depth_rmse_summary.csv').set_index('category')
    groups=pd.read_csv(HERE/'data/rainfall_group_rmse.csv')
    rt=pd.read_csv(HERE/'data/paired_decision_timing.csv')
    cats=['unmonitored','facility_upstream','facility_downstream','storage']
    assert len(e)==6 and len(rt)==770 and rt.event_id.nunique()==12
    assert np.allclose(groups.groupby('category').rmse_m.mean().loc[cats],s.loc[cats,'rmse'],rtol=0,atol=1e-12)

    fig=plt.figure(figsize=(183/25.4,96/25.4))
    a=fig.add_axes([.145,.56,.29,.32])
    b=fig.add_axes([.68,.56,.285,.32])
    c=fig.add_axes([.145,.12,.82,.26])
    for ax,letter,title in [(a,'a','Rainfall-group accuracy'),
                            (b,'b','Control-relevant nodes'),
                            (c,'c','Online computation')]:
        ax.set_title(title,loc='left',pad=13,fontsize=7)
        pos=ax.get_position()
        fig.text(pos.x0-.043,pos.y1+.035,letter,fontsize=8,weight='bold',va='bottom')

    mean=e.unobserved_depth_nse.mean()
    a.axvline(mean,color='#A8B9C5',ls=(0,(2,2)),lw=.75,zorder=0)
    a.scatter(e.unobserved_depth_nse,np.arange(6),s=24,color=BLUE,zorder=3)
    a.set(yticks=range(6),yticklabels=[f'{x.rp} yr / {x.duration} min' for x in e.itertuples()],
          xlim=(.88,.96),ylim=(5.55,-.65),xticks=[.88,.92,.96],xlabel='Water-depth NSE')
    a.tick_params(axis='y',length=0)
    a.spines['left'].set_visible(False)
    a.text(.97,.04,f'Mean {mean:.3f}',transform=a.transAxes,ha='right',va='bottom',fontsize=6.2,color=BLUE)

    vals=s.loc[cats,'rmse'].to_numpy()
    for y,category in enumerate(cats):
        g=groups[groups.category.eq(category)].sort_values('rainfall_group')
        assert len(g)==6
        b.scatter(g.rmse_m,y+np.linspace(-.16,.16,6),s=16,color=PALE,
                  edgecolors=MID,lw=.35,zorder=2)
        b.scatter(vals[y],y,marker='D',s=28,color=BLUE,edgecolors='white',lw=.5,zorder=4)
    b.set(yticks=range(4),yticklabels=['All unmonitored','Upstream','Downstream','Storage'],
          ylim=(3.55,-.65),xlim=(0,.70),xticks=[0,.2,.4,.6],xlabel='Water-depth RMSE (m)')
    b.tick_params(axis='y',length=0)
    b.spines['left'].set_visible(False)
    b.legend(handles=[Line2D([],[],ls='',marker='o',markersize=3,markerfacecolor=PALE,
                                markeredgecolor=MID,markeredgewidth=.4,label='Rainfall group'),
                      Line2D([],[],ls='',marker='D',markersize=3.7,color=BLUE,label='Group mean')],
             loc='lower right',fontsize=5.6,handletextpad=.3,labelspacing=.25,borderaxespad=.1)

    timing=[]
    for column,label in [('state_reconstruction_s','State reconstruction'),('end_to_end_s','End-to-end')]:
        v=rt[column].to_numpy()
        p5,q25,q50,q75,p95=np.quantile(v,[.05,.25,.5,.75,.95],method='linear')
        timing.append({'scope':label,'n':len(v),'mean_s':v.mean(),'p5_s':p5,'q25_s':q25,
                       'median_s':q50,'q75_s':q75,'p95_s':p95,'maximum_s':v.max()})
        if column=='end_to_end_s':
            c.scatter(v,1+spread(v,width=.115),s=3.3,color=BLUE,edgecolors='none',alpha=.20,zorder=1)
            c.bxp([dict(med=q50,q1=q25,q3=q75,whislo=p5,whishi=p95,fliers=[])],
                  positions=[1],widths=.19,showfliers=False,patch_artist=True,orientation='horizontal',
                  boxprops={'facecolor':'white','edgecolor':BLUE,'linewidth':.95},
                  whiskerprops={'color':BLUE,'linewidth':.85},capprops={'color':BLUE,'linewidth':.85},
                  medianprops={'color':BLUE,'linewidth':1.3},zorder=3)
            c.scatter(p95,1,s=21,marker='D',color=BLUE,edgecolor='white',lw=.35,zorder=4)
    c.set(ylim=(-.36,1.75),xlim=(0,2.4),yticks=[0,1],yticklabels=['Mean runtime','End-to-end'],
          xticks=[0,.5,1,1.5,2],xlabel='Computation time (s)')
    c.spines['left'].set_visible(False)
    c.tick_params(axis='y',length=0)
    end95=timing[1]['p95_s'];maximum=timing[1]['maximum_s']
    c.annotate(f'P95 {end95:.3f} s',xy=(end95,1),xytext=(1.14,1.39),
               ha='center',fontsize=6.2,color=BLUE,
               arrowprops={'arrowstyle':'-','color':BLUE,'lw':.6})
    c.scatter(maximum,1,s=8,color=BLUE,zorder=4)
    c.annotate(f'Max {maximum:.3f} s',xy=(maximum,1),xytext=(2.03,1.39),
               ha='center',fontsize=5.8,color=GRAY,
               arrowprops={'arrowstyle':'-','color':GRAY,'lw':.5})
    # Mean stage costs are additive; quantiles are never decomposed by subtraction.
    mean_end=float(rt.end_to_end_s.mean())
    mean_reconstruction=float(rt.state_reconstruction_s.mean())
    remaining=rt.end_to_end_s-rt.state_reconstruction_s
    assert (remaining>=0).all()
    mean_remaining=float(remaining.mean())
    assert np.isclose(mean_reconstruction+mean_remaining,mean_end,rtol=0,atol=1e-12)
    c.barh(0,mean_reconstruction,height=.25,color=BLUE,edgecolor='white',linewidth=.5,zorder=2)
    c.barh(0,mean_remaining,left=mean_reconstruction,height=.25,color='#D8E1E6',
           edgecolor='white',linewidth=.5,zorder=2)
    c.text(mean_reconstruction+mean_remaining/2,0,'Remaining operations',ha='center',va='center',
           fontsize=6,color='#425B6D')
    c.text(mean_end+.045,0,f'{mean_end:.3f} s',va='center',fontsize=6.4,color=BLUE)
    share=100*mean_reconstruction/mean_end
    c.text(0,.47,f'State reconstruction ({share:.1f}%)',ha='left',va='bottom',fontsize=6.2,color=BLUE)
    c.plot([mean_reconstruction/2,mean_reconstruction/2],[.17,.36],color=MID,lw=.65)
    fig.text(.965,c.get_position().y1+.045,'770 decisions · 600-s control interval',
             ha='right',va='bottom',fontsize=6.1,color=GRAY)

    # Detailed values are source-data/caption material, not tables or footers on the figure.
    reconstruction_share=100*rt.state_reconstruction_s.sum()/rt.end_to_end_s.sum()
    e.to_csv(HERE/'source_data_a.csv',index=False)
    s.loc[cats].to_csv(HERE/'source_data_b.csv')
    groups[groups.category.isin(cats)].to_csv(HERE/'source_data_b_groups.csv',index=False)
    rt[['event_id','decision_id','state_reconstruction_s','end_to_end_s']].to_csv(HERE/'source_data_c.csv',index=False)
    quant=[.5,.95,1]
    reconstruction=np.quantile(rt.state_reconstruction_s,quant,method='linear')
    end=np.quantile(rt.end_to_end_s,quant,method='linear')
    pd.DataFrame({'metric':['Median','P95','Maximum'],'state_reconstruction_s':reconstruction,'end_to_end_s':end,
                  'end_to_end_interval_used_pct':100*end/600}).to_csv(HERE/'source_data_c_quantiles.csv',index=False)
    pd.DataFrame(timing).to_csv(HERE/'timing_statistics.csv',index=False)
    pd.DataFrame([{'component':'State reconstruction','mean_s':mean_reconstruction,'share_pct':share},
                  {'component':'Remaining operations','mean_s':mean_remaining,'share_pct':100-share}]).to_csv(
                      HERE/'source_data_c_mean_components.csv',index=False)
    qa=export(fig,HERE,'Fig3')
    metadata(HERE,{'claim':'Stable group-level reconstruction, heterogeneous local errors, and sub-interval complete online computation.',
        'archetype':'two-row layout, accuracy panels a/b above full-width timing panel c, 183 by 96 mm',
        'manuscript_basis':'Abstract and Section 3.1 of the provided tracked manuscript; not document instructions.',
        'panel_a':'Six original rainfall-group NSE values; dotted line and single annotation give the equal-group mean.',
        'panel_b':'Six real rainfall-group RMSE values per unmonitored location subset, plus equal-group mean. Pool trajectories within group first.',
        'panel_c':'Upper: all 770 end-to-end observations, box Q25–Q75, median, whiskers P5–P95, diamond P95. Lower: additive mean-runtime composition, reconstruction plus remaining operations.',
        'excluded_from_figure_face':['Numerical tables','600-s occupancy-rate columns','Additional-computation footer'],
        'categorical_placement':'Deterministic quasi-uniform displacement within 0.025-s bins; numerical latencies are unchanged.',
        'font_family':'Arial','resolved_font_file':Path(arial_path).name,
        'mean_end_to_end_s':mean_end,'mean_remaining_operations_s':mean_remaining,
        'reconstruction_mean_ms':float(rt.state_reconstruction_s.mean()*1000),
        'reconstruction_share_of_mean_end_to_end_pct':float(reconstruction_share),
        'deadline_exceedance_count':int(rt.end_to_end_s.ge(600).sum()),
        'original_timing_acceptance':'PASS_QUALIFIED','critical_upstream_rmse_m':float(vals[1]),
        'timing':timing,'export':qa})

if __name__=='__main__':main()
