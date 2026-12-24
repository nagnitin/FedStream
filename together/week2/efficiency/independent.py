"""Second pass using independent formulas for fitted linear models and the cost table."""
from collections import Counter
import math
from xml.etree import ElementTree
import numpy as np
import torch
from student1.week2.alternatives import REPORT, read, load, dataset, predict
from .cost import measurements, source


def check_fits():
    torch.set_num_threads(1)
    _,x,y = dataset("train")
    _,test,target = dataset("test")
    assert len(x)==119881 and len(test)==28387
    a,b,z = [v.numpy().astype("float64") for v in (x,y,test)]
    # Penalize the ten speed coefficients, leave the intercept unpenalized.
    for name in ("Ridge","ARIMA"):
        rows = [r for r in read("history.csv") if r["model"]==name]
        setting = int(min(rows,key=lambda r:float(r["validation_mse"]))["setting"])
        if name=="Ridge":
            design = np.column_stack((a,np.ones(len(a))))
            penalty = math.sqrt(setting)*np.eye(11)[:10]
            coef = np.linalg.lstsq(np.vstack((design,penalty)),
                                   np.vstack((b,np.zeros((10,5)))),rcond=None)[0]
            expected = np.column_stack((z,np.ones(len(z))))@coef
        else:
            delta = np.diff(a,axis=1)
            beta = np.linalg.lstsq(delta[:,-setting:],b[:,0]-a[:,-1],rcond=None)[0]
            for _ in range(5):
                step = np.diff(z,axis=1)[:,-setting:]@beta
                z = np.column_stack((z,z[:,-1]+step))
            expected = z[:,-5:]
        expected = np.maximum(expected,0)
        actual = predict(load(name),test).numpy()
        np.testing.assert_allclose(actual,expected,rtol=3e-5,atol=6e-5)
        print("PASS",name,"independent test RMSE",np.mean((expected-target.numpy())**2)**.5)


def check_report():
    rows = read("comparison.csv")
    trials = measurements()
    assert Counter(r["model"] for r in trials if r["operation"]=="predict")==Counter(
        {r["model"]:2 for r in rows})
    for row in rows:
        name = row["model"]
        for op in ("predict","update"):
            if op=="update":
                if name in ("Last value","Mean of 10"):
                    assert not row["update_ms"] and not row["fit_s"]
                    continue
                members = ["LSTM","GRU","RNN"] if name=="All three" else name.split(" (")[0].split(" + ")
                times = {r["model"]:float(r["elapsed_s"]) for r in read("fit_times.csv")}
                assert math.isclose(sum(times[m] for m in members),float(row["fit_s"]))
            else:
                members = [name]
            ms,mj,rss = 0,0,0
            for m in members:
                part = [r for r in trials if r["model"]==m and r["operation"]==op]
                assert len(part)==2
                weights = [int(r["calls"]) for r in part]
                ms += np.average([1000*float(r["seconds"])/w for r,w in zip(part,weights)],weights=weights)
                mj += np.average([3.6e9*(float(r["cpu_kwh"])+float(r["ram_kwh"]))/w
                                  for r,w in zip(part,weights)],weights=weights)
                rss = max(rss,max(int(r["peak_rss_bytes"]) for r in part)/2**20)
            np.testing.assert_allclose([ms,mj,rss],[float(row[op+"_"+k]) for k in ("ms","mJ","rss_MiB")])
    for stem in ("accuracy","tradeoff","training","resources","loss"):
        root = ElementTree.parse(REPORT/(stem+".svg")).getroot()
        assert len(root)>20 and "nan" not in ElementTree.tostring(root,encoding="unicode").lower()
    sheet = source("together/week2/results.csv")
    team = {(r["Experiment"],r["Metric"]):r["Value"] for r in sheet if r["Student"]=="Team"}
    assert len(team)==sum(1 for row in rows for k,v in row.items() if k!="model" and v)
    for row in rows:
        for key,value in row.items():
            if key!="model" and value:
                assert team[row["model"],key]==value
    print("PASS: weighted times, energy, RSS, five SVGs and",len(team),"shared figures")


if __name__=="__main__":
    check_fits()
    check_report()
