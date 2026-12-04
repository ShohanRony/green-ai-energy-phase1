import sys,json,csv,math,statistics as st
from pathlib import Path
R=Path(sys.argv[1]); sys.path.insert(0,str(R/'scripts/m1'))
from m1_pipeline import process_condition_energy, WindowPhase, read_thermal_thresholds_m1
from powermetrics_parser import parse_powermetrics_file
th=read_thermal_thresholds_m1(R/'config/thermal_thresholds_m1.json')
def cond_dir(s,c):
    d=R/f'results/m1/session_{s}/{c}'
    return d if (d/'summary.json').exists() else R/f'results/m1/session_{s}/{c}_rerun'
def energy(d,shift):
    arr={}
    for l in open(d/'arrivals_raw.jsonl'):
        if l.strip(): a=json.loads(l); arr[int(a['sample_k'])]=a
    ps=[]
    for i,s in enumerate(parse_powermetrics_file(d/'raw_powermetrics.txt'),1):
        s=dict(s); a=arr.get(i)
        if a: s['arrival_t']=float(a['arrival_perf'])
        ps.append(s)
    W=[]
    for r in csv.DictReader(open(d/'windows.csv')):
        W.append(WindowPhase(r['device'],r['arch'],r['condition'],int(r['size']),int(r['batch']),float(r['requested_s']),int(r['repeat']),r['phase'],float(r['start_t']),float(r['end_t']),int(r['batches'] or 0)))
    # shifting windows by +delta == shifting samples by -delta
    rows,summ=process_condition_energy(ps,W,time_shift_s=-shift,thermal_thresholds=th)
    return summ['gross_j_per_image_mean']
mac={(r['model'],r['state']):float(r['log_mac']) for r in csv.DictReader(open(R/'analysis/results/h2_input_m1.csv'))}
out=[]
check=[]
for shift in (-0.025,0.0,0.025):
    sm=[]
    for s in range(1,7):
        ds=[]
        for (m,c),lm in mac.items():
            e=energy(cond_dir(s,f'{m}_{c}'),shift); b=energy(cond_dir(s,f'{m}_fp32_ts'),shift)
            if shift==0.0:
                ref=json.load(open(cond_dir(s,f'{m}_{c}')/'summary.json'))['gross_j_per_image_mean']
                check.append(abs(e-ref)/ref)
            ds.append(math.log(e/b)-lm)
        sm.append(st.mean(ds))
    m=st.mean(sm); se=st.stdev(sm)/math.sqrt(6); t=2.570581835636314
    out.append((shift,m,se,m-t*se,m+t*se))
print("Exploratory? No: A13 pre-registered +/-25 ms window-boundary shift sensitivity.")
print("Method: all measurement-window boundaries shifted by delta; energy re-integrated with")
print("scripts/m1/m1_pipeline.process_condition_energy (time_shift_s = -delta), primary d-bar")
print("by session-mean t (df=5), 95% CI t(0.975,5)=2.5706.")
print(f"Reproduction check at delta=0: max relative difference vs committed summary.json = {max(check):.3e}")
print(f"{'delta_ms':>9} {'mean_d':>11} {'se':>10} {'ci_lower':>11} {'ci_upper':>11} {'exp_d':>9} {'exp_lo':>9} {'exp_hi':>9}")
for sh,m,se,lo,hi in out:
    print(f"{sh*1000:9.0f} {m:11.8f} {se:10.8f} {lo:11.8f} {hi:11.8f} {math.exp(m):9.6f} {math.exp(lo):9.6f} {math.exp(hi):9.6f}")
