"""Render the Week 2 report from saved logs. No example or synthetic inputs."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).with_name("search")
FAMILIES = ("LSTM", "GRU", "RNN")

plt.rcParams.update({"svg.fonttype":"none", "svg.hashsalt":"fedstream",
                     "font.family":"DejaVu Sans", "font.size":11,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#bbcbd3", "axes.labelcolor":"#29415c",
                     "text.color":"#18304b", "xtick.color":"#29415c",
                     "ytick.color":"#29415c"})
blue, teal, orange = "#254da1", "#00786a", "#c44916"


def read(path):
    with (OUT/path).open() as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return [float(r[key]) for r in rows]


def finish(fig, title, file):
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.tight_layout(pad=1.4)
    fig.savefig(OUT/(file+".svg"), metadata={"Date":None})
    path = OUT/(file+".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf8").splitlines())+"\n",
                    encoding="utf8",newline="\n")
    plt.close(fig)


def loss(ax, rows, title):
    for key, color, label in [("train_mse", blue, "Training"), ("validation_mse", orange, "Validation")]:
        ax.plot(values(rows,"epoch"), values(rows,key), color=color, label=label, marker=".")
    best = min(rows, key=lambda r: float(r["validation_mse"]))
    ax.scatter(float(best["epoch"]),float(best["validation_mse"]),facecolor="white",
               edgecolor=orange,zorder=4)
    ax.set(title=title, xlabel="Epoch", ylabel="MSE (Mbps²)", xticks=values(rows,"epoch"))
    ax.grid(axis="y",alpha=.22)


def main():
    trials, epochs, mixes, tests, trace = [read(n+".csv") for n in
                                            ("trials","epochs","mixes","test","trace")]
    chosen = next(r["model"] for r in mixes if int(r["selected"]))
    fig, axes = plt.subplots(4,3,figsize=(14,11),sharey=True)
    for ax,t in zip(axes.T.flat, trials):
        loss(ax, [r for r in epochs if r["run"] == t["run"]],
             f'{t["family"]}   /   {t["hidden"]} units   /   LR {t["lr"]}')
    finish(fig,"All 12 runs   |   Blue = training     Orange = validation     Ring = best epoch","grid")
    fig, axes = plt.subplots(2,2,figsize=(12,7))
    loss(axes[0,0],read("../learning.csv"),"Original LSTM   /   24 units   /   batch 256")
    axes[0,0].legend(frameon=False)
    for ax,name in zip(list(axes.flat)[1:],FAMILIES):
        best = min((r for r in trials if r["family"]==name),key=lambda r:float(r["validation_rmse"]))
        loss(ax,[r for r in epochs if r["run"]==best["run"]],
             f'{name}   /   {best["hidden"]} units   /   LR {best["lr"]}   /   batch 1024')
    finish(fig,"Loss after each epoch   |   Original run and validation finalists","loss")

    fig, axes = plt.subplots(1,3,figsize=(12,3.8))
    for ax,name in zip(axes,FAMILIES):
        matrix = [[float(next(t["validation_rmse"] for t in trials
                   if (t["family"], t["hidden"], t["lr"]) == (name,w,l)))
                   for l in ("0.001","0.005")] for w in ("12","24")]
        scores = values(trials,"validation_rmse")
        ax.imshow(matrix,cmap="YlGnBu_r",vmin=min(scores),vmax=max(scores),aspect="auto")
        for i,row in enumerate(matrix):
            for j,v in enumerate(row):
                ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v<min(scores)+.45*(max(scores)-min(scores)) else "#142335",weight="bold",fontsize=15)
        ax.set(title=name,xlabel="Learning rate",ylabel="Hidden units")
        ax.set_xticks([0,1],["0.001","0.005"])
        ax.set_yticks([0,1],["12","24"])
    finish(fig,"Best validation RMSE (Mbps)   |   Darker is better","tuning")

    fig,axes = plt.subplots(1,3,figsize=(13,6),sharey=True)
    names = [r["model"] for r in mixes]+["Last value","Mean of 10"]
    for ax,key,label in zip(axes,["validation_rmse","rmse_mbps","mae_mbps"],
                            ["Validation RMSE","Test RMSE","Test MAE"]):
        rows = mixes if key=="validation_rmse" else [r for r in tests if r["ahead_s"]=="all"]
        for r in rows:
            i = names.index(r["model"])
            v = float(r[key])
            color = orange if r["model"]==chosen else blue if i<3 else teal if i<13 else "#67778c"
            ax.barh(i,v,color=color,height=.62)
            ax.text(v+.07,i,f"{v:.3f}",va="center",fontsize=10)
        ax.set_yticks(range(len(names)),names)
        ax.set(xlim=(0,max(values(rows,key))*1.32),title=label,xlabel="Mbps")
    axes[0].invert_yaxis()
    finish(fig,"Model comparison   |   Orange marks the validation choice","comparison")
    fig,(a,b) = plt.subplots(2,1,figsize=(12,7))
    for name,color in zip(dict.fromkeys([chosen,*FAMILIES,"Last value","Mean of 10"]),
                          [orange,blue,teal,"#804891","#687685","#a47509"]):
        rows = [r for r in tests if r["model"]==name and r["ahead_s"]!="all"]
        a.plot(range(1,6),values(rows,"rmse_mbps"),label=name,marker="o",color=color)
    a.set(xticks=range(1,6),xlabel="Forecast horizon (seconds)",ylabel="Test RMSE (Mbps)")
    a.legend(loc="upper left",ncol=2,frameon=False,fontsize=9)
    b.plot(values(trace,"actual_5s"),label="Observed",color=blue)
    b.plot(values(trace,"predicted_5s"),label=chosen+" forecast",color=orange)
    b.set(title=trace[0]["phone"]+"   /   five seconds ahead",xlabel="Seconds from first input window",ylabel="Speed (Mbps)")
    b.legend(frameon=False)
    for ax in (a,b):
        ax.grid(axis="y",alpha=.22)
    finish(fig,"Held-out recordings   |   Error by horizon and first test sequence","forecast")


if __name__ == "__main__":
    main()
