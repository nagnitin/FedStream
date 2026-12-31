"""Plot recorded Week 4 CSV values. Optional local PNG exports use the same figures."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
A,B,C=[OUT.parents[1]/f"student{i}/week4" for i in (1,2,3)]
BLUE,AMBER,TEAL="#215a92","#ad491d","#00776b"


def save(fig,name,export):
    path=OUT/(name+".svg")
    fig.savefig(path,metadata={"Date":None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    if export:
        fig.savefig(export/(name+".png"),dpi=160)
    plt.close(fig)


def main(export=None):
    plt.rcParams.update({"svg.fonttype":"none","svg.hashsalt":"fedstream-w4-detail",
        "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
        "axes.titleweight":"bold","font.size":11,"axes.titlepad":12})
    val=pd.read_csv(A/"validation.csv")
    gain=(val.global_rmse-val.personal_rmse).sort_values()
    fig,ax=plt.subplots(figsize=(11,4.4),layout="constrained")
    ax.bar(np.arange(len(gain)),gain,color=np.where(gain>0,TEAL,AMBER))
    ax.axhline(0,color="#203040",lw=.9)
    ax.set_xticks(range(len(gain)),val.phone.loc[gain.index].str.split("_").str[-1])
    ax.set(title="Personalization reduced error on %d of %d validation recordings"%((gain>0).sum(),len(gain)),
           xlabel="Recording ID, ordered by change",ylabel="Global − personalized RMSE (Mbps)")
    ax.grid(axis="y",alpha=.25)
    save(fig,"validation",export)
    base=pd.read_csv(OUT/"baselines.csv").set_index("model")
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
    for ax,col in zip(axes,["rmse","mae"]):
        for name,color in [("FedProx",BLUE),("FedPer",AMBER)]:
            log=pd.read_csv(C/(name.lower()+".csv"))
            np.testing.assert_allclose(log[col].iloc[-1],base.loc[name.lower(),col])
            ax.plot(log["round"],log[col],color=color,lw=2,label=name)
        ax.axhline(base.loc["fedavg",col],ls="--",color=TEAL,label="FedAvg endpoint")
        ax.set(title="Test "+col.upper()+" (Mbps)",xlabel="Federated round",xticks=[1,5,10,15,20,25,30])
        ax.grid(alpha=.22)
        ax.legend(frameon=False,fontsize=10)
    save(fig,"rounds",export)
    coverage=pd.read_csv(C/"coverage.csv")
    pooled=pd.read_csv(OUT/"coverage.csv").set_index(["model","mode"])
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained",sharey=True)
    for ax,mode in zip(axes,["plain","blend"]):
        for name,label,color in zip(["fed_ridge","pers_ridge","lstm"],["Global Ridge","Personal Ridge","LSTM"],[BLUE,AMBER,TEAL]):
            rows=coverage[(coverage.model==name)&(coverage["mode"]==mode)]
            values=np.average(rows[["h1","h2","h3","h4","h5"]],axis=0,weights=rows.windows)
            np.testing.assert_allclose(values.mean(),pooled.loc[(name,mode),"coverage"])
            ax.plot(range(1,6),100*values,"o-",color=color,label=label)
        ax.axhline(90,ls="--",color="#444",lw=1)
        ax.text(1,92,"90% target",fontsize=10)
        ax.set(ylim=(0,100),xticks=range(1,6),xlabel="Forecast horizon (s)",title="Raw forecasts" if mode=="plain" else "Blended forecasts")
        ax.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("Observed lower-bound coverage (%)")
    axes[0].legend(loc="lower left",frameon=False,fontsize=10)
    save(fig,"horizons",export)
    play=pd.read_csv(B/"one_trace.csv")
    assert len(play)==15 and play.phone.nunique()==1 and play.chunks.eq(48).all()
    labels={"fed_ridge":"Global Ridge","pers_ridge":"Personal Ridge","lstm":"LSTM","baseline":"Baseline"}
    modes={"last":"last value","harmonic":"harmonic","robust":"RobustMPC","blend_safe":"blend + safe"}
    names=[labels[r.model]+" · "+modes.get(r.mode,r.mode) for r in play.itertuples()]
    colors=play.model.map(dict(baseline="#586671",fed_ridge=BLUE,pers_ridge=AMBER,lstm=TEAL))
    fig,axes=plt.subplots(1,3,figsize=(13,6.8),sharey=True,layout="constrained")
    for ax,key,label,fmt in zip(axes,["stall_s","mean_kbps","qoe"],["Stall time (s)","Mean bitrate (kbps)","Total QoE"],["%.2f","%.0f","%.2f"]):
        bars=ax.barh(names,play[key],color=colors,height=.62)
        ax.bar_label(bars,fmt=fmt,fontsize=10,padding=4)
        ax.set(title=label,xlim=(0,play[key].max()*1.28),xticks=[])
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Simulated playback on recording 002 · 48 chunks per policy",weight="bold")
    save(fig,"playback",export)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
