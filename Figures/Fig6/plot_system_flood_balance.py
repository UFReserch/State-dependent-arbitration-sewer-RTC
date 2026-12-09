"""Fig. 6(b): public system-wide totals only; node/spatial data are withheld."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from panel_layout import *
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    style();d=pd.read_csv(HERE/'data/system_flood_balance.csv')
    assert abs(d.volume_m3.iloc[0]+d.volume_m3.iloc[1]-d.volume_m3.iloc[2])<1e-6
    fig,ax=plt.subplots(figsize=(89/25.4,75/25.4));fig.subplots_adjust(left=.32,bottom=.2,right=.9,top=.87)
    values=d.volume_m3.to_numpy()/1e6;colors=[NAVY,RUST,TEAL]
    for i,(v,color) in enumerate(zip(values,colors)):
        ax.barh(i,v,color=color,height=.5)
        ax.text(v+.13 if v>=0 else v+.13,i,f'{v:+.2f}',ha='left',va='center',fontsize=7,color='white' if v<0 else NAVY)
    ax.axvline(0,color=GRAY,lw=.7);ax.spines['left'].set_visible(False)
    ax.set(yticks=range(3),yticklabels=d.component,ylim=(2.6,-.6),xlim=(-3.5,5.3),xlabel='Flooding volume (10⁶ m³)')
    ax.tick_params(axis='y',length=0)
    ax.set_title('b   Gross-to-net balance',loc='left')
    export(fig,HERE,'Fig6b')
