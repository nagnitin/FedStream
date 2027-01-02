from analyze_benchmark import results,out,folders,csv,st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def finish(name):
    plt.tight_layout()
    plt.savefig(out/(name+'.png'),dpi=160)
    plt.close()
for index,name,label in [(0,'latency','Time per operation (us)'),(2,'energy','Estimated net energy per operation (uJ) | Preliminary')]:
    plt.figure(figsize=(8,4))
    for k,r in results.items():
        vals=[v[index] for v in r]
        plt.barh(k,st.median(vals),color='#197b84')
        plt.scatter(vals,[k]*3,color='#e69533',zorder=3)
    plt.xscale('log')
    plt.xlabel(label)
    plt.title('Median and individual trials')
    finish(name)
plt.figure(figsize=(10,4))
for i,d in enumerate(folders[1:],1):
    with (d/'raw_measurements.csv').open() as f:
        rows=list(csv.DictReader(f))
    t=[float(x['uptime_s']) for x in rows]
    plt.plot([x-t[0] for x in t],[float(x['current_raw'])*float(x['voltage_raw'])/1e6 for x in rows],alpha=.65,label=f'Trial {i}')
plt.legend()
plt.xlabel('Elapsed seconds')
plt.ylabel('Estimated power (W) | Preliminary')
finish('power')

