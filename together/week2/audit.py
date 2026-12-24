"""Cross-check every added forecast and the two hardware trials."""
import json
import math
from itertools import product
import numpy as np
import torch
from student1.week2.alternatives import NEW, BASE, REPORT, OPTIONS, load, predict, read
from student2.week2.mpc import bandwidth
from .efficiency.cost import NAMES, measurements, components, build


def verify_alternatives(test, valid):
    history, errors = read("history.csv"), read("errors.csv")
    assert len(errors)==30 and len(history)==40
    assert {(r["model"],r["ahead_s"]) for r in errors}==set(product(NEW,"all 1 2 3 4 5".split()))
    for name in NEW:
        rows = [r for r in history if r["model"]==name]
        for setting in OPTIONS[name]:
            steps = [int(r["epoch"]) for r in rows if int(r["setting"])==setting]
            assert steps==([1] if name in ("ARIMA","Ridge") else list(range(1,7)))
        assert all(0<=float(r[k])<math.inf for r in rows for k in ("train_mse","validation_mse"))
        choice = min(rows,key=lambda r:float(r["validation_mse"]))
        saved = json.loads((REPORT/(name+".json")).read_text())
        assert (int(choice["setting"]),int(choice["epoch"]))==(saved["setting"],saved["epoch"])
        model = load(name)
        for data in (valid,test):
            x = torch.tensor(data[:,:10])
            p = predict(model,x).numpy()
            assert p.shape==(len(data),5) and np.isfinite(p).all() and p.min()>=0
            if name=="ARIMA":
                a = np.diff(data[:,:10].astype(float),axis=1)
                path = [data[:,9]]
                beta = np.array(saved["weights"]["coef"])
                for _ in range(5):
                    diff = a[:,-len(beta):]@beta
                    a = np.column_stack((a,diff))
                    path.append(path[-1]+diff)
                np.testing.assert_allclose(p,np.maximum(np.stack(path[1:],1),0),atol=5e-5,rtol=2e-5)
            diff = p.astype(float)-data[:,10:]
            if data is valid:
                np.testing.assert_allclose(np.mean(diff**2),float(choice["validation_mse"]),rtol=2e-5)
                np.testing.assert_allclose(np.sqrt(np.mean(diff**2)),saved["validation_rmse"],rtol=2e-5)
                continue
            for row in errors:
                if row["model"]!=name:
                    continue
                assert int(row["windows"])==len(test)
                e = diff if row["ahead_s"]=="all" else diff[:,int(row["ahead_s"])-1]
                np.testing.assert_allclose([np.sqrt(np.mean(e**2)),np.mean(np.abs(e))],
                                           [float(row["rmse_mbps"]),float(row["mae_mbps"])],rtol=2e-5)
            for values in p:
                assert bandwidth(values.tolist(),None)>0
    print("PASS: 10 additional settings, 40 loss records, 30 error rows and all five MPC inputs")


def verify_cost(retrained=False):
    raw = measurements()
    times = read("fit_times.csv")
    assert len(times)==len(BASE) and {r["model"] for r in times}==set(BASE)
    for r in times:
        assert 0<float(r["elapsed_s"])<math.inf
        m = r["model"]
        if m in NEW:
            saved = json.loads((REPORT/(m+".json")).read_text())
            epoch,score = saved["epoch"],saved["validation_rmse"]
        elif m=="Original":
            saved = min(read("../../../student1/week2/learning.csv"),key=lambda a:float(a["validation_rmse_mbps"]))
            epoch,score = int(saved["epoch"]),float(saved["validation_rmse_mbps"])
        else:
            saved = min((a for a in read("../../../student1/week2/search/trials.csv") if a["family"]==m),
                        key=lambda a:float(a["validation_rmse"]))
            epoch,score = int(saved["best_epoch"]),float(saved["validation_rmse"])
        assert epoch==int(r["selected_epoch"])
        baseline = float(r["validation_rmse"])
        assert math.isfinite(score) and 0 < baseline < math.inf
        if retrained:
            # Laptop timing describes a separate fit. Keep the architecture and
            # checkpoint checks strict, and expose cross-runtime variation.
            if m in NEW:
                assert saved["setting"] == {"Ridge":1,"ARIMA":3,"MLP":32,"CNN":8,"TCN":16}[m]
            elif m in ("LSTM","GRU","RNN"):
                assert int(saved["hidden"])==24 and float(saved["lr"])==.005
            print(f"{m} validation RMSE difference vs laptop {score-baseline:+.8f} Mbps")
        else:
            assert math.isclose(score,baseline,rel_tol=2e-4)
    wanted = {(m,op,t) for op,names in [("predict",NAMES),("update",BASE)]
              for m in names for t in ("1","2")}
    assert len(raw)==len(wanted)==60
    assert {(r["model"],r["operation"],r["trial"]) for r in raw}==wanted
    for r in raw:
        assert r["method"] and int(r["calls"])>0 and float(r["gpu_kwh"])==0
        assert int(r["batch"])==(1 if r["operation"]=="predict" else 256)
        assert float(r["seconds"])>=5
        for k in ("seconds","tracker_s","cpu_kwh","ram_kwh","peak_rss_bytes"):
            assert 0<float(r[k])<math.inf
    rows = read("comparison.csv")
    assert len(rows)==len(NAMES)==21
    for r,expected in zip(rows,build()):
        assert r=={k:str(v) for k,v in expected.items()}
        name = r["model"]
        tensors = [p for m in components(name) for p in load(m).state_dict().values()]
        size = sum(p.numel()*p.element_size() for p in tensors)
        assert size==int(r["weight_bytes"])==int(r["roundtrip_bytes"])//2
        assert size*20==int(r["ten_client_bytes"])
        for op in ("predict","update"):
            members = [name] if op=="predict" else components(name)
            for field,unit,scale in [("seconds","ms",1e3),("energy","mJ",3.6e9)]:
                total = 0
                for m in members:
                    runs = [a for a in raw if a["operation"]==op and a["model"]==m]
                    values = [float(a["seconds"]) if field=="seconds" else
                              float(a["cpu_kwh"])+float(a["ram_kwh"]) for a in runs]
                    total += scale*sum(values)/sum(int(a["calls"]) for a in runs)
                assert math.isclose(total,float(r[op+"_"+unit] or 0))
    print("PASS: 60 laptop trials, 21 forecasts, memory and communication arithmetic")
