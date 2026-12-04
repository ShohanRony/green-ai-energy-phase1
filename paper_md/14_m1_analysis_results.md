# 14. M1 analysis results

Self-contained source file for the paper-writing assistant (Bohrium). All content below is copied
verbatim from the repo (`green-ai-energy-phase1`) at commit `2044c1cecf3db09cbb8b2533fb24889f87d7fb65`
unless inside a section explicitly marked **AUTHOR/REVIEW NOTE**. Every table or verbatim block is
followed by a `Source:` line. The M1 machine is referred to throughout as "a borrowed MacBook Air
M1" — no location or address is given anywhere in this file.

---

## 14.1 `h2_primary_m1_output.txt`, full, verbatim

```
=== Environment ===
R version: R version 4.3.3 (2024-02-29)
lme4 version: 1.1.35.1
lmerTest version: 3.1.3

=== Primary H2 Test (fit_h2_primary) ===
primary_method: session_mean_t
complete_design: TRUE
estimate (mean d): 0.60227976
se: 0.00074832
df: 5.0000
p_one_sided (H0: mean d <= 0 vs H1: mean d > 0): 2.81000879e-14
ci_lower (95%): 0.60035614
ci_upper (95%): 0.60420337
exp_estimate: 1.82627753
exp_ci_lower: 1.82276785
exp_ci_upper: 1.82979396

=== Cross-Check Mixed Model (fit_h2_gap_model) ===
converged: FALSE
singular: FALSE
complete_design: TRUE
mu_hat (equal-weight contrast): 0.60227976
se: 0.00112449
df: 14.9992
p_one_sided: 7.85434324e-34
ci_lower (95%): 0.59988295
ci_upper (95%): 0.60467657
exp_mu_hat: 1.82627753
exp_ci_lower: 1.82190553
exp_ci_upper: 1.83066002

=== Per-Cell Descriptive Statistics (95% t-interval over sessions) ===
cell                                mean_d     se         df   ci_lower     ci_upper     exp_mean_d   exp_ci_lower exp_ci_upper
resnet18_pruned30                   0.330640   0.001670   5    0.326346     0.334934     1.391859     1.385895     1.397848    
resnet18_pruned50                   0.534522   0.002988   5    0.526841     0.542203     1.706633     1.693575     1.719792    
resnet18_pruned70                   1.111112   0.000977   5    1.108600     1.113623     3.037733     3.030115     3.045371    
mobilenet_v3_small_pruned30         0.282108   0.003403   5    0.273360     0.290856     1.325922     1.314374     1.337572    
mobilenet_v3_small_pruned50         0.502437   0.002682   5    0.495542     0.509332     1.652745     1.641388     1.664180    
mobilenet_v3_small_pruned70         0.864001   0.002738   5    0.856962     0.871040     2.372634     2.355992     2.389394    
efficientnet_b0_pruned30            0.305381   0.002556   5    0.298810     0.311952     1.357142     1.348254     1.366089    
efficientnet_b0_pruned50            0.551846   0.002405   5    0.545663     0.558030     1.736456     1.725752     1.747227    
efficientnet_b0_pruned70            0.938471   0.003458   5    0.929582     0.947359     2.556069     2.533450     2.578889    
```

Source: `analysis/results/h2_primary_m1_output.txt` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 14.2 `sensitivity_part1_m1_output.txt`, full, verbatim

```
=== Environment ===
R version: R version 4.3.3 (2024-02-29)
lme4 version: 1.1.35.1
lmerTest version: 3.1.3

=== 3a. Sensitivity & Secondary Fits (rq2_gap_model.R) ===
-- fit_sensitivity_free_intercept --
beta_hat (log_mac slope): 0.55544197
se: 0.00707112
df: 50.0000
t_stat (H0: beta >= 1): -62.86951969
p_one_sided: 1.47108202e-49

-- fit_anchored_slopes --
mean_slope: 0.56156353
se: 0.00286963
df: 51.0000
ci_lower (95%): 0.55580251
ci_upper (95%): 0.56732454
t_stat (H0: mean_slope >= 1): -152.78517504
p_one_sided: 7.51935718e-70

=== 3b. Diagnostics (rq2_diagnostics.R) ===
Note: No column adaptation required: h2_input.csv already provides required columns (session, model, state, log_ratio, log_mac).

-- fit_curvature_diagnostic --
quad_estimate: 0.08480531
quad_se: 0.00928190
quad_df: 49.0000
quad_ci_lower (95%): 0.06615263
quad_ci_upper (95%): 0.10345798
lrt_chisq: 53.70822567
lrt_df: 1
lrt_p: 2.32587421e-13
converged: TRUE
singular: TRUE
n_obs: 54
n_sessions: 6
n_models: 3

-- fit_heterogeneity_diagnostic --
per_model slopes:
  model                slope        se           df       ci_lower     ci_upper    
  efficientnet_b0      0.56796385   0.01137826   48.00    0.54508633   0.59084138  
  mobilenet_v3_small   0.58237142   0.01194773   48.00    0.55834889   0.60639394  
  resnet18             0.52742329   0.00990877   48.00    0.50750038   0.54734620  
lrt_chisq: 14.06983837
lrt_df: 2
lrt_p: 8.80589325e-04
converged: TRUE
singular: TRUE
n_obs: 54
n_sessions: 6
n_models: 3

=== 3c. bnrecal Subset Fit (fit_h2_gap_model) ===
Note: 6 conditions exist (3 missing by design under BNRECAL_SKIP).
converged: TRUE
singular: FALSE
complete_design: FALSE
error: Not all 9 cells are present in the data to compute the equal-weight mean

=== 3d. Decision Rule D2r1 (FP32-TS vs FP32-eager TOST) ===
Equivalence margin: log(1.05) = +/-0.04879016, df = 5, SD threshold = 0.0593
Architecture: resnet18
  n_sessions: 6
  mean log ratio: -0.04611637
  sd: 0.00083728
  90% CI: [ -0.04680514 , -0.04542759 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE
  sd <= 0.0593 threshold: 0.00083728 <= 0.0593 is TRUE

Architecture: mobilenet_v3_small
  n_sessions: 6
  mean log ratio: -0.01428121
  sd: 0.00664654
  90% CI: [ -0.01974892 , -0.00881350 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE
  sd <= 0.0593 threshold: 0.00664654 <= 0.0593 is TRUE

Architecture: efficientnet_b0
  n_sessions: 6
  mean log ratio: -0.00454058
  sd: 0.00615092
  90% CI: [ -0.00960057 , 0.00051942 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE
  sd <= 0.0593 threshold: 0.00615092 <= 0.0593 is TRUE

=== 3e. Decision Rule D3r1 (Weight Dependence: bnrecal vs zero-finetune TOST) ===
Equivalence margin: log(1.05) = +/-0.04879016, df = 5
Pair: resnet18_pruned30_bnrecal vs resnet18_pruned30
  n_sessions: 6
  mean log ratio: -0.00217576
  sd: 0.00274344
  90% CI: [ -0.00443262 , 0.00008110 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE

Pair: resnet18_pruned50_bnrecal vs resnet18_pruned50
  n_sessions: 6
  mean log ratio: -0.00402176
  sd: 0.00463612
  90% CI: [ -0.00783562 , -0.00020790 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE

Pair: resnet18_pruned70_bnrecal vs resnet18_pruned70
  n_sessions: 6
  mean log ratio: -0.00131263
  sd: 0.00337470
  90% CI: [ -0.00408879 , 0.00146353 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE

Pair: mobilenet_v3_small_pruned30_bnrecal vs mobilenet_v3_small_pruned30
  n_sessions: 6
  mean log ratio: 0.00209812
  sd: 0.00718794
  90% CI: [ -0.00381497 , 0.00801121 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE

Pair: efficientnet_b0_pruned30_bnrecal vs efficientnet_b0_pruned30
  n_sessions: 6
  mean log ratio: -0.00073152
  sd: 0.00742755
  90% CI: [ -0.00684172 , 0.00537869 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE

Pair: efficientnet_b0_pruned50_bnrecal vs efficientnet_b0_pruned50
  n_sessions: 6
  mean log ratio: 0.00492914
  sd: 0.00855842
  90% CI: [ -0.00211136 , 0.01196964 ]
  bounded within [-log(1.05), +log(1.05)]: TRUE

Overall D3r1 verdict (YES only if all 6 are bounded): YES

=== 3f. Section 6 Per-State Ratios (relative to same-session arch fp32_ts) ===
Geometric mean over 6 sessions, 95% t-interval on log r (df = 5), exp transformed.

condition                            model              n    geom_mean_r  ci_lower_95  ci_upper_95  mean_log_r   se_log_r    
efficientnet_b0_fp32_eager           efficientnet_b0    6    1.004551     0.998087     1.011056     0.004541     0.002511    
efficientnet_b0_int8                 efficientnet_b0    6    0.024398     0.024005     0.024798     -3.713241    0.006325    
efficientnet_b0_pruned30             efficientnet_b0    6    0.700285     0.695699     0.704902     -0.356268    0.002556    
efficientnet_b0_pruned30_bnrecal     efficientnet_b0    6    0.699773     0.694458     0.705129     -0.356999    0.002966    
efficientnet_b0_pruned50             efficientnet_b0    6    0.500099     0.497016     0.503201     -0.692949    0.002405    
efficientnet_b0_pruned50_bnrecal     efficientnet_b0    6    0.502570     0.499136     0.506028     -0.688019    0.002667    
efficientnet_b0_pruned70             efficientnet_b0    6    0.304172     0.301481     0.306888     -1.190161    0.003458    
mobilenet_v3_small_fp32_eager        mobilenet_v3_small 6    1.014384     1.007333     1.021484     0.014281     0.002713    
mobilenet_v3_small_pruned30          mobilenet_v3_small 6    0.706716     0.700561     0.712926     -0.347126    0.003403    
mobilenet_v3_small_pruned30_bnrecal  mobilenet_v3_small 6    0.708201     0.705330     0.711083     -0.345028    0.001580    
mobilenet_v3_small_pruned50          mobilenet_v3_small 6    0.510698     0.507189     0.514231     -0.671977    0.002682    
mobilenet_v3_small_pruned70          mobilenet_v3_small 6    0.313188     0.310991     0.315400     -1.160953    0.002738    
resnet18_fp32_eager                  resnet18           6    1.047196     1.046277     1.048117     0.046116     0.000342    
resnet18_int8                        resnet18           6    1.376325     1.371315     1.381353     0.319417     0.001419    
resnet18_pruned30                    resnet18           6    0.673660     0.670773     0.676558     -0.395030    0.001670    
resnet18_pruned30_bnrecal            resnet18           6    0.672195     0.667927     0.676491     -0.397206    0.002478    
resnet18_pruned50                    resnet18           6    0.430072     0.426781     0.433388     -0.843804    0.002988    
resnet18_pruned50_bnrecal            resnet18           6    0.428345     0.426494     0.430204     -0.847826    0.001685    
resnet18_pruned70                    resnet18           6    0.273396     0.272710     0.274083     -1.296834    0.000977    
resnet18_pruned70_bnrecal            resnet18           6    0.273037     0.272297     0.273780     -1.298147    0.001057    
```

Source: `analysis/results/sensitivity_part1_m1_output.txt` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 14.3 `h2_input_m1.csv`, full

```csv
session,model,state,log_ratio,log_mac
1,resnet18,pruned30,-0.38850673885417525,-0.7256703722655053
1,resnet18,pruned50,-0.8298484164496767,-1.3783261914707137
1,resnet18,pruned70,-1.299432449234629,-2.4079456086518722
1,mobilenet_v3_small,pruned30,-0.3627350578088809,-0.6292338548162927
1,mobilenet_v3_small,pruned50,-0.6721103635687788,-1.1744140020843914
1,mobilenet_v3_small,pruned70,-1.1607333025196347,-2.0249533563957662
1,efficientnet_b0,pruned30,-0.3527311037278274,-0.6616485135005743
1,efficientnet_b0,pruned50,-0.6936009948688326,-1.244794798846191
1,efficientnet_b0,pruned70,-1.2015153112531887,-2.1286317858706076
2,resnet18,pruned30,-0.399563494890179,-0.7256703722655053
2,resnet18,pruned50,-0.849061306103659,-1.3783261914707137
2,resnet18,pruned70,-1.2975451310755675,-2.4079456086518722
2,mobilenet_v3_small,pruned30,-0.3449115370518653,-0.6292338548162927
2,mobilenet_v3_small,pruned50,-0.6746187093431457,-1.1744140020843914
2,mobilenet_v3_small,pruned70,-1.1533474115679596,-2.0249533563957662
2,efficientnet_b0,pruned30,-0.3466652663350257,-0.6616485135005743
2,efficientnet_b0,pruned50,-0.6853904826114178,-1.244794798846191
2,efficientnet_b0,pruned70,-1.1820563727220688,-2.1286317858706076
3,resnet18,pruned30,-0.39468210096534684,-0.7256703722655053
3,resnet18,pruned50,-0.8472877356892449,-1.3783261914707137
3,resnet18,pruned70,-1.299677414342641,-2.4079456086518722
3,mobilenet_v3_small,pruned30,-0.34225603555640954,-0.6292338548162927
3,mobilenet_v3_small,pruned50,-0.6628711689679657,-1.1744140020843914
3,mobilenet_v3_small,pruned70,-1.1586209896899575,-2.0249533563957662
3,efficientnet_b0,pruned30,-0.36309243020612914,-0.6616485135005743
3,efficientnet_b0,pruned50,-0.6948904524564433,-1.244794798846191
3,efficientnet_b0,pruned70,-1.1972283734283966,-2.1286317858706076
4,resnet18,pruned30,-0.3937451204955828,-0.7256703722655053
4,resnet18,pruned50,-0.8423810517639848,-1.3783261914707137
4,resnet18,pruned70,-1.2954370986524477,-2.4079456086518722
4,mobilenet_v3_small,pruned30,-0.3464746220449947,-0.6292338548162927
4,mobilenet_v3_small,pruned50,-0.6692871640757899,-1.1744140020843914
4,mobilenet_v3_small,pruned70,-1.1619565698739909,-2.0249533563957662
4,efficientnet_b0,pruned30,-0.3606879730219415,-0.6616485135005743
4,efficientnet_b0,pruned50,-0.6862745784606563,-1.244794798846191
4,efficientnet_b0,pruned70,-1.1856821883496282,-2.1286317858706076
5,resnet18,pruned30,-0.3993175752620087,-0.7256703722655053
5,resnet18,pruned50,-0.849275184436006,-1.3783261914707137
5,resnet18,pruned70,-1.2943427693992997,-2.4079456086518722
5,mobilenet_v3_small,pruned30,-0.34786419941803215,-0.6292338548162927
5,mobilenet_v3_small,pruned50,-0.6827318293237563,-1.1744140020843914
5,mobilenet_v3_small,pruned70,-1.1732334176542198,-2.0249533563957662
5,efficientnet_b0,pruned30,-0.3537932853953805,-0.6616485135005743
5,efficientnet_b0,pruned50,-0.6987085599950761,-1.244794798846191
5,efficientnet_b0,pruned70,-1.181036742513483,-2.1286317858706076
6,resnet18,pruned30,-0.39436771063787723,-0.7256703722655053
6,resnet18,pruned50,-0.844969097471265,-1.3783261914707137
6,resnet18,pruned70,-1.2945696540723455,-2.4079456086518722
6,mobilenet_v3_small,pruned30,-0.3385130324303358,-0.6292338548162927
6,mobilenet_v3_small,pruned50,-0.6702406661234797,-1.1744140020843914
6,mobilenet_v3_small,pruned70,-1.1578235592635648,-2.0249533563957662
6,efficientnet_b0,pruned30,-0.360634970088501,-0.6616485135005743
6,efficientnet_b0,pruned50,-0.6988265123328137,-1.244794798846191
6,efficientnet_b0,pruned70,-1.1934487267140401,-2.1286317858706076
```

Source: `analysis/results/h2_input_m1.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 14.4 `condition_energy_m1.csv`, full

```csv
session,condition,gross_j_per_image_mean
1,efficientnet_b0_pruned70,0.17780245156386199
1,mobilenet_v3_small_pruned30,0.11557635148385316
1,efficientnet_b0_pruned50,0.29547594457421134
1,resnet18_fp32_ts,0.03580228371598632
1,resnet18_fp32_eager,0.037478605256790185
1,resnet18_int8,0.04908563235781093
1,mobilenet_v3_small_pruned30_bnrecal,0.11741946448792802
1,efficientnet_b0_pruned30,0.4154894898683807
1,resnet18_pruned50_bnrecal,0.01545975470773476
1,resnet18_pruned70_bnrecal,0.009792349928642691
1,resnet18_pruned70,0.00976279988830975
1,resnet18_pruned30,0.024276406274243517
1,mobilenet_v3_small_pruned50,0.08482209453406557
1,mobilenet_v3_small_fp32_ts,0.1661126912824499
1,mobilenet_v3_small_fp32_eager,0.16819098156629128
1,efficientnet_b0_fp32_eager,0.5932689703274246
1,efficientnet_b0_int8,0.014264950657449503
1,efficientnet_b0_fp32_ts,0.5912201324332991
1,resnet18_pruned30_bnrecal,0.024280122050255006
1,resnet18_pruned50,0.015613926898134673
1,efficientnet_b0_pruned30_bnrecal,0.4181252935782808
1,mobilenet_v3_small_pruned70,0.052035861164053995
2,mobilenet_v3_small_pruned50,0.08276703038811548
2,efficientnet_b0_fp32_eager,0.5841064994760505
2,resnet18_pruned30_bnrecal,0.023672098387540513
2,resnet18_pruned30,0.023694159159220397
2,mobilenet_v3_small_fp32_eager,0.16465698940346268
2,resnet18_pruned70,0.009652789419569352
2,efficientnet_b0_pruned50_bnrecal,0.2925017301997669
2,efficientnet_b0_fp32_ts,0.5820680238659338
2,efficientnet_b0_pruned30_bnrecal,0.4075061691992274
2,resnet18_pruned70_bnrecal,0.0096250125532097
2,efficientnet_b0_pruned30,0.4115465160969144
2,efficientnet_b0_int8,0.014051719711645108
2,mobilenet_v3_small_fp32_ts,0.16249520728754843
2,resnet18_pruned50,0.015115651914101873
2,mobilenet_v3_small_pruned30,0.11509259412186909
2,efficientnet_b0_pruned50,0.2933002527664802
2,resnet18_fp32_eager,0.03698910569624845
2,resnet18_pruned50_bnrecal,0.01510898259903058
2,resnet18_fp32_ts,0.03533210581231886
2,resnet18_int8,0.048520735425774696
2,mobilenet_v3_small_pruned30_bnrecal,0.11549657374506514
2,mobilenet_v3_small_pruned70,0.05128001453990179
2,efficientnet_b0_pruned70,0.17848970913878895
3,efficientnet_b0_fp32_ts,0.5661284126517251
3,mobilenet_v3_small_fp32_eager,0.1591914909534202
3,mobilenet_v3_small_pruned30_bnrecal,0.11155307925838866
3,efficientnet_b0_int8,0.014014664753115328
3,efficientnet_b0_pruned70,0.17098785943370887
3,mobilenet_v3_small_fp32_ts,0.15699824869482618
3,resnet18_fp32_ts,0.03519394134444335
3,efficientnet_b0_pruned50,0.28257117831586637
3,mobilenet_v3_small_pruned70,0.04928469865610356
3,resnet18_pruned70,0.00959456250762997
3,resnet18_int8,0.048438134908063424
3,mobilenet_v3_small_pruned50,0.08091210819320983
3,mobilenet_v3_small_pruned30,0.11149487379601464
3,efficientnet_b0_pruned30,0.3937548469352077
3,resnet18_pruned30_bnrecal,0.023666378573000958
3,resnet18_pruned70_bnrecal,0.009602043947211618
3,efficientnet_b0_fp32_eager,0.5660426203003582
3,resnet18_pruned30,0.023716994197516886
3,resnet18_fp32_eager,0.03690767250124424
3,resnet18_pruned50,0.015083270431831415
3,efficientnet_b0_pruned50_bnrecal,0.2829999941096185
3,resnet18_pruned50_bnrecal,0.015050206636623313
3,efficientnet_b0_pruned30_bnrecal,0.39491222750304145
4,resnet18_pruned70_bnrecal,0.009618385930430056
4,resnet18_pruned70,0.00965429029679808
4,resnet18_pruned50_bnrecal,0.015049360747961782
4,efficientnet_b0_pruned70,0.17211476725889596
4,efficientnet_b0_pruned30,0.39274310494046805
4,resnet18_int8,0.04864409247852821
4,resnet18_pruned50,0.015187283316613487
4,efficientnet_b0_pruned30_bnrecal,0.3958069578814762
4,mobilenet_v3_small_pruned70,0.049274593133909445
4,efficientnet_b0_int8,0.014023280775108572
4,resnet18_pruned30,0.023785933702408637
4,mobilenet_v3_small_fp32_ts,0.15749050422759064
4,mobilenet_v3_small_fp32_eager,0.1614593085214862
4,resnet18_pruned30_bnrecal,0.023796915561434016
4,efficientnet_b0_pruned50,0.28360122544855704
4,mobilenet_v3_small_pruned30_bnrecal,0.1112896073824542
4,resnet18_fp32_ts,0.03526318512938475
4,mobilenet_v3_small_pruned50,0.08064670931991613
4,resnet18_fp32_eager,0.03693103890035859
4,efficientnet_b0_fp32_eager,0.5709727287244813
4,efficientnet_b0_pruned50_bnrecal,0.2832823380634464
4,mobilenet_v3_small_pruned30,0.11137362541753038
4,efficientnet_b0_fp32_ts,0.5633176587484383
5,efficientnet_b0_pruned50,0.29221962240743254
5,resnet18_pruned30_bnrecal,0.023612338925459112
5,mobilenet_v3_small_pruned50,0.08356204677364394
5,efficientnet_b0_pruned30_bnrecal,0.41091036193242503
5,resnet18_pruned70_bnrecal,0.009656202217501927
5,mobilenet_v3_small_pruned70,0.05116664437627273
5,mobilenet_v3_small_fp32_eager,0.16612653306009362
5,efficientnet_b0_fp32_ts,0.5876985880335709
5,efficientnet_b0_int8,0.014083648976001678
5,mobilenet_v3_small_pruned30,0.1167992980993103
5,resnet18_pruned70,0.00971323596439987
5,resnet18_int8,0.0486866500526394
5,resnet18_fp32_eager,0.03707168935970626
5,mobilenet_v3_small_pruned30_bnrecal,0.1164533025213757
5,efficientnet_b0_fp32_eager,0.5935389389934221
5,resnet18_fp32_ts,0.03543968570018699
5,mobilenet_v3_small_fp32_ts,0.16539247079631833
5,resnet18_pruned50,0.015158433939837651
5,resnet18_pruned30,0.023772148918407263
5,efficientnet_b0_pruned70,0.18040015531445133
5,efficientnet_b0_pruned30,0.4125762040034851
5,resnet18_pruned50_bnrecal,0.015181142463400077
5,efficientnet_b0_pruned50_bnrecal,0.2980792888673416
6,mobilenet_v3_small_pruned30_bnrecal,0.11264322508609254
6,resnet18_pruned30,0.02371306403078945
6,efficientnet_b0_pruned30,0.39930716615250844
6,resnet18_pruned70_bnrecal,0.009646966125821763
6,resnet18_fp32_eager,0.03684509180112102
6,efficientnet_b0_int8,0.014043917746522581
6,mobilenet_v3_small_pruned30,0.11304235266149232
6,efficientnet_b0_fp32_ts,0.5727022400545553
6,resnet18_pruned30_bnrecal,0.023621802784445985
6,mobilenet_v3_small_fp32_ts,0.15858259841669947
6,mobilenet_v3_small_pruned50,0.08112854865451678
6,efficientnet_b0_pruned50_bnrecal,0.2852694724931134
6,efficientnet_b0_pruned70,0.17362836887790478
6,efficientnet_b0_pruned30_bnrecal,0.39632078216365935
6,resnet18_pruned70,0.009639065631827025
6,efficientnet_b0_pruned50,0.2847294463833314
6,mobilenet_v3_small_pruned70,0.04982176934578964
6,resnet18_fp32_ts,0.03517704825899872
6,resnet18_int8,0.04868952506435753
6,resnet18_pruned50,0.015111026881514406
6,mobilenet_v3_small_fp32_eager,0.16127702667453675
6,resnet18_pruned50_bnrecal,0.015051521078636432
6,efficientnet_b0_fp32_eager,0.5710170873167622
1,efficientnet_b0_pruned50_bnrecal,0.2984935928436105
```

Source: `analysis/results/condition_energy_m1.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 14.5 Diff proving the `*_m1.R` scripts differ only in file paths

```diff
--- analysis/run_h2_primary.R	2026-10-16 18:21:06.439901150 +0600
+++ analysis/run_h2_primary_m1.R	2026-12-02 20:18:22.551101887 +0600
@@ -10,8 +10,8 @@
 
 source(file.path(repo_root, "analysis", "rq2_gap_model.R"))
 
-input_path <- file.path(repo_root, "analysis", "results", "h2_input.csv")
-output_path <- file.path(repo_root, "analysis", "results", "h2_primary_output.txt")
+input_path <- file.path(repo_root, "analysis", "results", "h2_input_m1.csv")
+output_path <- file.path(repo_root, "analysis", "results", "h2_primary_m1_output.txt")
 
 data <- read.csv(input_path, stringsAsFactors = FALSE)
 validate_h2_gap_input_v1(data)
```

Source: `analysis/run_h2_primary.R` vs `analysis/run_h2_primary_m1.R` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

```diff
--- analysis/run_sensitivity_part1.R	2026-10-16 18:37:12.807948086 +0600
+++ analysis/run_sensitivity_part1_m1.R	2026-12-02 20:18:27.881115753 +0600
@@ -12,9 +12,9 @@
 source(file.path(repo_root, "analysis", "rq2_diagnostics.R"))
 source(file.path(repo_root, "analysis", "helpers.R"))
 
-h2_input_path <- file.path(repo_root, "analysis", "results", "h2_input.csv")
-condition_energy_path <- file.path(repo_root, "analysis", "results", "condition_energy.csv")
-output_path <- file.path(repo_root, "analysis", "results", "sensitivity_part1_output.txt")
+h2_input_path <- file.path(repo_root, "analysis", "results", "h2_input_m1.csv")
+condition_energy_path <- file.path(repo_root, "analysis", "results", "condition_energy_m1.csv")
+output_path <- file.path(repo_root, "analysis", "results", "sensitivity_part1_m1_output.txt")
 
 h2_data <- read.csv(h2_input_path, stringsAsFactors = FALSE)
 cond_energy <- read.csv(condition_energy_path, stringsAsFactors = FALSE)
```

Source: `analysis/run_sensitivity_part1.R` vs `analysis/run_sensitivity_part1_m1.R` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 14.6 Why sensitivity part 2 was not run

Quoted verbatim from the deviation note (full note also in `12_m1_deviations_and_chronology.md`):

```
(1) `run_sensitivity_part2_m1.R` was not created. `run_sensitivity_part2.R`
depends on x86-only instrumentation that has no M1 equivalent: the
package-0/psys RAPL split (`pkg_gross`/`psys_gross` columns in
`condition_energy_specs.csv`) and the `thermal_pkg_throttle_count_delta`
counter used for the A11 throttle audit. M1 has a single powermetrics
`CPU Power` channel (no package/psys split) and a frequency+pressure-based
thermal guard (Amendment A13), not a throttle-count delta. A path-only copy
of this script would either crash on missing columns or require fabricating
data to run; neither was done. This has no effect on the primary H2 result:
the primary test, mixed-model cross-check, per-architecture slopes, D2r1,
D3r1 and the Table-4 ratios all come from `run_h2_primary.R` and
`run_sensitivity_part1.R`, both of which were run on M1 data unmodified.
```

Source: `docs/deviations/D-M1-analysis-notes-2026-12-02.md` (1) @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 14.7 A13 pre-registered +/-25 ms window-shift sensitivity (computed 2026-12-03)

Amendment A13 registered: "A sensitivity analysis shifting all window boundaries by +/-25 ms will be
computed and reported with the results". It was computed on 2026-12-03 from the committed raw data
(`raw_powermetrics.txt`, `arrivals_raw.jsonl`, `windows.csv` in every M1 condition folder), re-using
the runner's own integration function `scripts/m1/m1_pipeline.process_condition_energy` unchanged
(its `time_shift_s` argument; shifting windows by +delta equals shifting samples by -delta). The
0 ms run reproduces every committed `gross_j_per_image_mean` exactly (max relative difference 0),
and the primary estimate 0.60227976.

Output, verbatim:

```
Exploratory? No: A13 pre-registered +/-25 ms window-boundary shift sensitivity.
Method: all measurement-window boundaries shifted by delta; energy re-integrated with
scripts/m1/m1_pipeline.process_condition_energy (time_shift_s = -delta), primary d-bar
by session-mean t (df=5), 95% CI t(0.975,5)=2.5706.
Reproduction check at delta=0: max relative difference vs committed summary.json = 0.000e+00
 delta_ms      mean_d         se    ci_lower    ci_upper     exp_d    exp_lo    exp_hi
      -25  0.60222921 0.00073632  0.60033643  0.60412198  1.826185  1.822732  1.829645
        0  0.60227976 0.00074832  0.60035614  0.60420337  1.826278  1.822768  1.829794
       25  0.60228433 0.00075096  0.60035392  0.60421475  1.826286  1.822764  1.829815
```

Script (computed; inline):

```python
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
```

Source: computed from `results/m1/session_{1..6}/*/{raw_powermetrics.txt,arrivals_raw.jsonl,windows.csv}`
and `analysis/results/h2_input_m1.csv` @ 5c5c0acf4bd3d705de942af82f2b2253528eb044. NOT YET COMMITTED to the repo as an output file:
the author should commit this script and output (suggested: `analysis/m1_window_shift_sensitivity.py`,
`analysis/results/m1_window_shift_sensitivity.txt`) before submission.

---

## 14.8 Exploratory: d excluding the four chance-level cells (M1)

EXPLORATORY, not registered; the M1 counterpart of the x86 recomputation reported in the manuscript
(Section 4.4: cells with top-1 accuracy at or below 10.5% excluded). The same four cells are at chance
on M1 (accuracy identical to x86 within 0.08 pp, file 15.1).

Output, verbatim:

```
EXPLORATORY (not registered): M1 counterpart of x86 d_excluding_chance_cells.txt
Excluded cells (at/near 10-class chance accuracy, same four as x86): resnet18_pruned70, mobilenet_v3_small_pruned50, mobilenet_v3_small_pruned70, efficientnet_b0_pruned70
Method: per session, mean d over the remaining 5 cells; one-sample t over 6 session means, df=5.
session_means: 0.40245028, 0.40281633, 0.39949300, 0.40202208, 0.39814299, 0.40047248
mean_d: 0.40089953
se: 0.00075495
ci_lower (95%): 0.39895887
ci_upper (95%): 0.40284018
exp_mean_d: 1.493167
exp_ci_lower: 1.490272
exp_ci_upper: 1.496068
```

Script (computed; inline):

```python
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
```

Source: computed from `analysis/results/h2_input_m1.csv` @ 5c5c0acf4bd3d705de942af82f2b2253528eb044. NOT YET COMMITTED to the repo; the
author should commit it (suggested `analysis/results/d_excluding_chance_cells_m1.txt`).
