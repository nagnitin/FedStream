"""Recalculate the search results from checkpoints and independent ZIP windows."""
import csv
import json
import math
from itertools import product
import numpy as np
import torch
from .search_models import OUT, FAMILIES, WIDTHS, RATES, EPOCHS, BATCH, SEED, Network, blends
from .train import predict


def rows(name):
    with (OUT / (name+".csv")).open() as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=2e-5, abs_tol=2e-5), (a,b)


def errors(p, y):
    diff = p.astype("float64") - y
    return np.sqrt(np.mean(diff**2)), np.mean(np.abs(diff))


def verify_search(test, valid, keys):
    history, trials = rows("epochs"), rows("trials")
    assert len(history) == 72 and len(trials) == 12
    assert {(t["family"],int(t["hidden"]),float(t["lr"])) for t in trials} == set(
        product(FAMILIES, WIDTHS, RATES))
    assert len({t["run"] for t in trials}) == 12
    for t in trials:
        assert (int(t["batch"]),int(t["seed"]),int(t["epochs"])) == (BATCH,SEED,EPOCHS)
        part = [r for r in history if r["run"] == t["run"]]
        assert [int(r["epoch"]) for r in part] == list(range(1,EPOCHS+1))
        assert all(0 <= float(r[k]) < math.inf for r in part for k in ("train_mse","validation_mse"))
        best = min(part,key=lambda r:float(r["validation_mse"]))
        assert best["epoch"] == t["best_epoch"]
        close(math.sqrt(float(best["validation_mse"])),t["validation_rmse"])
    preds = [[],[]]
    for family in FAMILIES:
        win = min((t for t in trials if t["family"]==family),key=lambda t:float(t["validation_rmse"]))
        saved = json.loads((OUT/(family+".json")).read_text())
        assert saved["run"] == win["run"]
        model = Network(family,int(win["hidden"]))
        model.load_state_dict({k:torch.tensor(v) for k,v in saved["weights"].items()})
        for parts,data in zip(preds,(valid,test)):
            parts.append(predict(model.eval(),torch.tensor(data[:,:10])).numpy())
        close(errors(preds[0][-1],valid[:,10:])[0],win["validation_rmse"])

    mixes = rows("mixes")
    assert len(mixes) == 13
    outputs = {"Last value":test[:,9:10].repeat(5,axis=1),
               "Mean of 10":test[:,:10].mean(1,keepdims=True).repeat(5,axis=1)}
    for r,(name,weights) in zip(mixes,blends()):
        assert r["model"] == name and tuple(float(r[k]) for k in FAMILIES) == weights
        close(sum(weights),1)
        v,p = [np.average(np.stack(parts),axis=0,weights=weights) for parts in preds]
        rmse,mae = errors(v,valid[:,10:])
        close(rmse,r["validation_rmse"])
        close(mae,r["validation_mae"])
        outputs[name] = p
    chosen = min(mixes,key=lambda r:float(r["validation_rmse"]))["model"]
    assert [r["model"] for r in mixes if int(r["selected"])] == [chosen]
    scores = rows("test")
    assert len(scores) == 90
    assert {(r["model"],r["ahead_s"]) for r in scores} == set(product(outputs,"all 1 2 3 4 5".split()))
    for r in scores:
        assert int(r["windows"]) == len(test)
        h = slice(None) if r["ahead_s"]=="all" else int(r["ahead_s"])-1
        rmse,mae = errors(outputs[r["model"]][:,h],test[:,10:][:,h])
        close(rmse,r["rmse_mbps"])
        close(mae,r["mae_mbps"])
    trace = rows("trace")
    assert len(trace)==120
    for i,r in enumerate(trace):
        assert (r["phone"],r["segment"],r["input_end"]) == keys[i]
        close(r["actual_5s"],test[i,-1])
        close(r["predicted_5s"],outputs[chosen][i,-1])
    print("PASS: 12 trials, 72 epochs, 10 blends, 90 test rows and 120 trace points")
