from analyze_benchmark import audit,out,json
report=dict(status='Unverified. Assumes mA, mV and uAh. Counter is coarse.',runs=audit)
(out/'sensor_validation.json').write_text(json.dumps(report,indent=2))

