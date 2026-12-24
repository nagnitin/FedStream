"""Measure one complete fit per selected configuration, excluding file I/O."""
from time import perf_counter
import torch
from student1.week2.alternatives import BASE, NEW, FAMILIES, fit, dataset, write, read
from student1.week2.search_models import fit as recurrent
from student1.week2.train import SEED, Predictor, predict


def original(x,y,vx,vy):
    torch.manual_seed(SEED)
    model = Predictor()
    opt = torch.optim.Adam(model.parameters(),lr=.005)
    best = float("inf")
    for epoch in range(1,11):
        model.train()
        for idx in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            (model(x[idx])-y[idx]).square().mean().backward()
            opt.step()
        score = (predict(model.eval(),vx)-vy).square().mean().sqrt().item()
        (predict(model,x)-y).double().square().mean().item()
        if score<best:
            best = score
            checkpoint = {k:v.clone() for k,v in model.state_dict().items()}
            selected = epoch
    model.load_state_dict(checkpoint)
    return selected,best


def main():
    torch.set_num_threads(1)
    _,x,y = dataset("train")
    _,vx,vy = dataset("validation")
    torch.optim.Adam(Predictor().parameters())
    history = read("history.csv")
    rows = []
    for name in BASE:
        if name in NEW:
            setting = int(min((r for r in history if r["model"]==name),
                              key=lambda r:float(r["validation_mse"]))["setting"])
        start = perf_counter()
        if name=="Original":
            epoch,score = original(x,y,vx,vy)
        elif name in FAMILIES:
            result,_ = recurrent(name,24,.005,x,y,vx,vy,[])
            epoch,score = result["best_epoch"],result["validation_rmse"]
        else:
            result = fit(name,setting,x,y,vx,vy,[])
            epoch,score = result["epoch"],result["validation_rmse"]
        seconds = perf_counter()-start
        rows.append(dict(model=name,elapsed_s=seconds,selected_epoch=epoch,validation_rmse=score))
        print(rows[-1],flush=True)
    write("fit_times.csv",rows)


if __name__=="__main__":
    main()
