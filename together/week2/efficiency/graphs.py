"""Render directly from the measured CSV files. SVG text stays selectable."""
from html import escape
from student1.week2.alternatives import REPORT, read


def canvas(w,h,title,subtitle):
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="#fff"/>']
    def text(x,y,s,size=14,color="#17324d",weight=400,anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" '
                     f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')
    text(22,34,title,23,weight=700)
    text(22,61,subtitle,15,"#456180")
    return lines,text


def save(lines,name):
    (REPORT/(name+".svg")).write_text("\n".join(lines+["</svg>"])+"\n",encoding="utf8",newline="\n")


def bars(rows,name,title,caption,columns):
    lines,text = canvas(1170,123+len(rows)*32,title,caption)
    text(22,95,"Forecast",15,weight=700)
    for j,r in enumerate(rows):
        y = 122+32*j
        if j%2==0:
            lines.append(f'<rect x="10" y="{y-20}" width="1150" height="30" fill="#f1f6fa"/>')
        text(22,y,r["model"],14,weight=600)
    for i,(key,label,digits) in enumerate(columns):
        left = 214+238*i
        text(left,95,label,14,weight=700)
        maximum = max(float(r[key] or 0) for r in rows)
        for j,r in enumerate(rows):
            y = 122+32*j
            if r[key]=="":
                text(left,y,"n/a",13)
                continue
            v = float(r[key])
            width = 140*v/maximum
            color = ("#315ea5","#007664","#9c5119","#7657a3")[i]
            lines.append(f'<rect x="{left}" y="{y-13}" width="{width:.2f}" height="15" rx="2" fill="{color}"/>')
            text(left+223,y,f"{v:,.{digits}f}",14,anchor="end")
    save(lines,name)


def curves():
    rows = read("history.csv")
    lines,text = canvas(1140,550,"Training and validation loss on the added neural models",
                        "Blue = training MSE     Orange = validation MSE     All panels use the same scale in Mbps².")
    top = max(float(r[k]) for r in rows for k in ("train_mse","validation_mse"))
    end = 10*(int(top/10)+1)
    for j,(name,setting) in enumerate(dict.fromkeys((r["model"],r["setting"]) for r in rows
                                                   if r["model"] in ("MLP","CNN","TCN"))):
        left = 60+372*(j//2)
        y = 266+235*(j%2)
        part = [r for r in rows if (r["model"],r["setting"])==(name,setting)]
        text(left,y-167,name+"   /   width "+setting,16,weight=700)
        for tick in (0,end//2,end):
            ty = y-tick*145/end
            text(left-8,ty+4,tick,12,anchor="end")
            lines.append(f'<path d="M{left} {ty}h288" stroke="#c8d6df"/>')
        for k,c in [("train_mse","#254da1"),("validation_mse","#c44916")]:
            pts = []
            for r in part:
                x = left+(int(r["epoch"])-1)*57.6
                v = y-145*float(r[k])/end
                pts.append(f"{x:.1f},{v:.1f}")
                lines.append(f'<circle cx="{x}" cy="{v:.1f}" r="3.5" fill="{c}"/>')
                if k=="train_mse":
                    text(x,y+17,r["epoch"],12,anchor="middle")
            lines.append(f'<polyline points="{" ".join(pts)}" stroke="{c}" stroke-width="2.5" fill="none"/>')
        text(left+144,y+35,"Epoch",12,anchor="middle")
    save(lines,"loss")


def tradeoff(rows):
    from math import log10
    lines,text = canvas(1000,520,"How much accuracy does a faster forecast give up?",
                        "Lower left is better. Log scale on time. Outlined points have no faster, equally accurate rival.")
    def x(v):
        return 90+310*(log10(v)+2.75)
    def y(v):
        return 450-470*(v-4.55)
    for v in (.002,.005,.01,.02,.05,.1,.2,.5):
        lines.append(f'<path d="M{x(v):.2f} 90V450" stroke="#dce5ec"/>')
        text(x(v),470,v,anchor="middle")
    for v in (4.6,4.7,4.8,4.9,5,5.1,5.2,5.3):
        lines.append(f'<path d="M90 {y(v):.2f}H960" stroke="#dce5ec"/>')
        text(76,y(v)+4,v,anchor="end")
    text(90,84,"Test RMSE (Mbps)",13)
    text(520,502,"Milliseconds per prediction",16,anchor="middle")
    for r in rows:
        ms,err = float(r["predict_ms"]),float(r["test_rmse"])
        px,py = x(ms),y(err)
        front = not any(float(s["predict_ms"])<=ms and float(s["test_rmse"])<=err
                        and (float(s["predict_ms"])<ms or float(s["test_rmse"])<err) for s in rows)
        name = r["model"]
        color = "#a04112" if name in ("Ridge","LSTM") else "#257875" if "+" not in name and name!="All three" else "#8d9eb7"
        if front:
            lines.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="10" stroke="#18304b" fill="none"/>')
        lines.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" fill="{color}"><title>{escape(name)}</title></circle>')
        if name in ("Ridge","LSTM","CNN","MLP","Last value","Mean of 10","ARIMA","TCN"):
            text(px+12,py+(-10 if name!="LSTM" else 19),name,14,color,600)
    save(lines,"tradeoff")


def main():
    rows = read("comparison.csv")
    bars(sorted(rows,key=lambda r:float(r["test_rmse"])),"accuracy",
         "Accuracy and prediction cost across 21 forecasts",
         "Lower is better. Each call uses ten readings and returns five speeds. Energy is estimated on a laptop.",
         [("test_rmse","Test RMSE (Mbps)",4),("test_mae","Test MAE (Mbps)",4),
          ("predict_ms","Time (ms)",4),("predict_mJ","CPU + RAM (mJ)",3)])
    bars([r for r in rows if r["update_ms"]],"training",
         "Training cost on the same laptop",
         "Updates use 256 windows. Ridge and ARIMA refit on that batch. Ensemble costs sum the member costs.",
         [("fit_s","Full fit (s)",4),("update_ms","Update (ms)",3),
          ("update_mJ","Update (mJ)",2),("update_rss_MiB","Process RSS (MiB)",1)])
    bars(rows,"resources","Memory and communication per forecast method",
         "Model tensors include cached coefficients. RSS covers the whole process. Round trips model one download and one upload.",
         [("parameters","Parameters",0),("resident_tensor_bytes","Model tensors (bytes)",0),
          ("predict_rss_MiB","Process RSS (MiB)",1),("roundtrip_bytes","Round trip (bytes)",0)])
    curves()
    tradeoff(rows)


if __name__=="__main__":
    main()
