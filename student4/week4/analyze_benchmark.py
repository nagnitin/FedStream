from pathlib import Path
import csv,json,statistics as st
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
out=root/'results'
results=defaultdict(list)
audit=[]
blocks=[]
folders=sorted((root/'raw_measurements').glob('formal_*'))
assert len(folders)==4, 'Expected one baseline and three trials'
for i,d in enumerate(folders):
 m=json.loads((d/"experiment_metadata.json").read_text())
 assert m['trial']==i and m['timing_checks_passed']
 if i==0: files=m['files']
 assert files==m["files"]
 thermal=[x.split()[-1] for x in (d/'sensor.log').read_text().splitlines() if x.startswith('THERMAL')]
 print(i,len(thermal),set(thermal),set(x.split(' ',2)[2] for x in m['state_checks']))
 rows=list(csv.DictReader((d/'raw_measurements.csv').open()))
 assert all(x['status']=='Discharging' for x in rows)
 t,c,v,q=[[float(x[k]) for x in rows] for k in ('uptime_s','current_raw','voltage_raw','charge_counter_raw')]
 p=[a*b/1e6 for a,b in zip(c,v)]
 def integ(y,a,b):
  assert t[0]<=a<b<=t[-1]
  s=0
  for x,z,u,w in zip(t,t[1:],y,y[1:]):
   assert z>x
   l,r=max(a,x),min(b,z)
   if l<r:s+=(r-l)*(u+(w-u)*((l+r)/2-x)/(z-x))
  return s
 h=integ(c,t[0],t[-1])/3600
 drop=(q[0]-q[-1])/1000
 audit.append(dict(trial=i,samples=len(t),thermal_codes=sorted(set(thermal)),integrated_mAh=h,counter_mAh=drop,absolute_difference_pct=100*abs(h-drop)/drop if drop else None))
 for b in csv.DictReader((d/'intervals.csv').open()):
  if b['phase']=='warmup':continue
  a,z=[int(b[k])/1e9 for k in ('start_ns','end_ns')]
  power=integ(p,a,z)/(z-a)
  if not i:idle=power;print('idle',idle);continue
  us=(z-a)*1e6/int(b['operation_count'])
  results[b['method']].append((us,power,(power-idle)*us))

  blocks.append([i,b['method'],z-a,int(b['operation_count']),us,power,idle,(power-idle)*us])
assert len(results)==8 and all(len(r)==3 for r in results.values())
def save(name,header,data):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split(','))
        w.writerows(data)
if __name__=='__main__':
    save('trial_comparison.csv','trial,method,duration_s,operations,us_per_op,estimated_W,idle_W,estimated_net_uJ_per_op',blocks)
    save('latency_results.csv','method,median_us_per_op,mean_us_per_op,sample_sd_us_per_op',
         ([k,st.median(x),st.mean(x),st.stdev(x)] for k,r in results.items() for x in [[v[0] for v in r]]))
    save('device_energy.csv','method,estimated_median_W,estimated_median_net_uJ_per_op,status',
         ([k,st.median(v[1] for v in r),st.median(v[2] for v in r),'preliminary_units_unverified'] for k,r in results.items()))

