import sys,csv,math,statistics as st
R=sys.argv[1]
rows=list(csv.DictReader(open(f'{R}/analysis/results/h2_input_m1.csv')))
ex={('resnet18','pruned70'),('mobilenet_v3_small','pruned50'),('mobilenet_v3_small','pruned70'),('efficientnet_b0','pruned70')}
sm=[st.mean(float(r['log_ratio'])-float(r['log_mac']) for r in rows if r['session']==s and (r['model'],r['state']) not in ex) for s in '123456']
m=st.mean(sm);se=st.stdev(sm)/6**.5;t=2.570581835636314
print("EXPLORATORY (not registered): M1 counterpart of x86 d_excluding_chance_cells.txt")
print("Excluded cells (at/near 10-class chance accuracy, same four as x86): resnet18_pruned70, mobilenet_v3_small_pruned50, mobilenet_v3_small_pruned70, efficientnet_b0_pruned70")
print("Method: per session, mean d over the remaining 5 cells; one-sample t over 6 session means, df=5.")
print("session_means:",", ".join(f"{x:.8f}" for x in sm))
print(f"mean_d: {m:.8f}\nse: {se:.8f}\nci_lower (95%): {m-t*se:.8f}\nci_upper (95%): {m+t*se:.8f}")
print(f"exp_mean_d: {math.exp(m):.6f}\nexp_ci_lower: {math.exp(m-t*se):.6f}\nexp_ci_upper: {math.exp(m+t*se):.6f}")
