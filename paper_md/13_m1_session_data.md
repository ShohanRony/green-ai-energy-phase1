# 13. M1 session data

Self-contained source file for the paper-writing assistant (Bohrium). All content below is copied
verbatim from the repo (`green-ai-energy-phase1`) at commit `2044c1cecf3db09cbb8b2533fb24889f87d7fb65`
unless inside a section explicitly marked **AUTHOR/REVIEW NOTE**, or the labelled computed table in
13.8. Every table or verbatim block is followed by a `Source:` line. The M1 machine is referred to
throughout as "a borrowed MacBook Air M1" — no location or address is given anywhere in this file.

---

## 13.1 Session summary table

| session | seed | session_start_uptime_s | n_conditions | voids | reruns | mean idle_power_w_mean | battery state | commit |
|---|---|---|---|---|---|---|---|---|
| 1 | 4001 | 1401.892922 | 23 | 1 | 1 | 0.136669 | not available (gate file not committed to repo; see note below) | 32a757b |
| 2 | 4002 | 984.357706 | 23 | 0 | 0 | 0.050469 | not available (gate file not committed to repo; see note below) | 88fa7d7 |
| 3 | 4003 | 807.828546 | 23 | 0 | 0 | 0.048328 | not available (gate file not committed to repo; see note below) | 4042dcf |
| 4 | 4004 | 678.839764 | 23 | 0 | 0 | 0.054115 | not available (gate file not committed to repo; see note below) | f1085df |
| 5 | 4005 | 443.486986 | 23 | 0 | 0 | 0.048806 | not available (gate file not committed to repo; see note below) | 8c6e194 |
| 6 | 4006 | 452.379563 | 23 | 0 | 0 | 0.059158 | not available (gate file not committed to repo; see note below) | a2c98e3 |

Source: `results/m1/session_{1..6}/{session_log.json,void_log.json,*/summary.csv}` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

**AUTHOR/REVIEW NOTE on "battery state":** the pre-launch gate checks (`logs/session_N_gate.txt`)
record `pmset -g batt` output (e.g. "Now drawing from 'AC Power' ... 100%; charged") for every
session, confirmed AC-powered and charged/charging in all 6 cases at the time this file was
written, but these gate-check text files were never committed to the repo — they live only on the
researcher's laptop. Per the "copy outputs VERBATIM from repo files" rule, no `Source:` line can be
given for a non-repo file, so the column above says "not available" rather than citing an
unsourceable fact. If this is wanted in the manuscript, the gate files should be committed to the
repo first.

## 13.2 Session 1

`void_log.json`, full verbatim:

```json
{
  "session": 1,
  "voids": [
    {
      "condition": "efficientnet_b0_pruned50_bnrecal",
      "is_rerun": false,
      "crashed": true,
      "thermal_flagged": false,
      "error_text": "Traceback (most recent call last):\n  File \"/Users/shohan/green-ai-m1/repo/scripts/m1/m1_session_runner.py\", line 255, in process_condition\n    res = condition_runner(\n          ^^^^^^^^^^^^^^^^^\n  File \"/Users/shohan/green-ai-m1/repo/scripts/m1/m1_condition_runner.py\", line 582, in measure_condition\n    verify_live_arrivals_coverage(arrivals, phase_windows)\n  File \"/Users/shohan/green-ai-m1/repo/scripts/m1/m1_condition_runner.py\", line 199, in verify_live_arrivals_coverage\n    raise RuntimeError(\nRuntimeError: Condition voided: sample 475 overlapping window idle_after (repeat 5) lacks live arrival (captured post-mortem).\n"
    }
  ]
}
```

Source: `results/m1/session_1/void_log.json` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

Per-condition table (session 1, 23 conditions, in `conditions` order from `session_log.json`):

| condition | windows | voided | thermal_flagged | gross_j_per_image_mean | images_per_s_mean | above_idle_fraction_mean | idle_power_w_mean | weights | quantized_engine | input_source_path |
|---|---|---|---|---|---|---|---|---|---|---|
| efficientnet_b0_pruned70 | 24 | False | False | 0.17780245156386199 | 28.72170483784112 | 0.9789445946682667 | 0.10755228422064457 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30 | 24 | False | False | 0.11557635148385316 | 44.798870719031676 | 0.9737001328089364 | 0.13617809571988734 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50 | 24 | False | False | 0.29547594457421134 | 17.490952997597635 | 0.9739924744358066 | 0.13440429900628212 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_ts | 24 | False | False | 0.03580228371598632 | 169.8962432350564 | 0.9759856258550742 | 0.14615068749725796 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_eager | 24 | False | False | 0.037478605256790185 | 158.06381797443376 | 0.9790392681730644 | 0.12418808360074624 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_int8 | 24 | False | False | 0.04908563235781093 | 246.2576659862611 | 0.9882903621565866 | 0.1416358300888962 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30_bnrecal | 24 | False | False | 0.11741946448792802 | 44.61022130698968 | 0.975370654518816 | 0.12899843020148188 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30 | 24 | False | False | 0.4154894898683807 | 12.55873264987439 | 0.9762913471291756 | 0.12371046131882746 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50_bnrecal | 24 | False | False | 0.01545975470773476 | 404.3632825982752 | 0.9760668039228116 | 0.14966485481856967 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70_bnrecal | 24 | False | False | 0.009792349928642691 | 645.8241372753334 | 0.9787770556613176 | 0.13427685783115492 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70 | 24 | False | False | 0.00976279988830975 | 646.9459694063453 | 0.9791532731282816 | 0.13168594308271134 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30 | 24 | False | False | 0.024276406274243517 | 253.73918169285528 | 0.9801403417354416 | 0.12237796576441451 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned50 | 24 | False | False | 0.08482209453406557 | 61.35783905977117 | 0.9740535998799983 | 0.13508705695972745 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_ts | 24 | False | False | 0.1661126912824499 | 31.553958002759988 | 0.9758589552526654 | 0.12654490372843005 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_eager | 24 | False | False | 0.16819098156629128 | 31.070070716198178 | 0.9747913833106446 | 0.1317556293263769 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_eager | 24 | False | False | 0.5932689703274246 | 8.738426343920684 | 0.972919522317872 | 0.14038389067139448 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_int8 | 24 | False | False | 0.014264950657449503 | 422.5460951359118 | 0.9780840669001832 | 0.13209029206643047 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_ts | 24 | False | False | 0.5912201324332991 | 8.81315789604996 | 0.9738292625200418 | 0.13633467049705672 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30_bnrecal | 24 | False | False | 0.024280122050255006 | 253.91930877925282 | 0.9775056416152708 | 0.13869055246880013 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50 | 24 | False | False | 0.015613926898134673 | 400.5236088370359 | 0.9757451722369138 | 0.15171401322535788 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30_bnrecal | 24 | False | False | 0.4181252935782808 | 12.533565346690354 | 0.9673331795896163 | 0.1711101997298928 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned70 | 24 | False | False | 0.052035861164053995 | 99.98450211755065 | 0.9689409355349876 | 0.16160762694659253 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50_bnrecal_rerun | 24 | False | False | 0.2984935928436105 | 17.49205718671333 | 0.9737087185839856 | 0.13725134488240837 | checkpoint | None | /Users/shohan/green-ai-m1/data |

Source: `results/m1/session_1/*/summary.csv`, `*/environment.json`, `*/windows.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65 (data committed in `32a757b`)

## 13.3 Session 2

`void_log.json`, full verbatim:

```json
{
  "session": 2,
  "voids": []
}
```

Source: `results/m1/session_2/void_log.json` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

Per-condition table (session 2, 23 conditions, in `conditions` order from `session_log.json`):

| condition | windows | voided | thermal_flagged | gross_j_per_image_mean | images_per_s_mean | above_idle_fraction_mean | idle_power_w_mean | weights | quantized_engine | input_source_path |
|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_small_pruned50 | 24 | False | False | 0.08276703038811548 | 62.54047364177285 | 0.9908660667605202 | 0.04731519374946548 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_eager | 24 | False | False | 0.5841064994760505 | 8.908161968846295 | 0.988588366485669 | 0.05934806931790783 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30_bnrecal | 24 | False | False | 0.023672098387540513 | 262.3409207234422 | 0.9920877454670015 | 0.04917597753635613 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30 | 24 | False | False | 0.023694159159220397 | 262.3484651876997 | 0.9923931961775951 | 0.04731227469500328 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_eager | 24 | False | False | 0.16465698940346268 | 31.709198889936612 | 0.986869788787668 | 0.06860094200163823 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70 | 24 | False | False | 0.009652789419569352 | 652.5109606333946 | 0.9926868533953516 | 0.0460899937884153 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50_bnrecal | 24 | False | False | 0.2925017301997669 | 17.810931265886655 | 0.9875354452256522 | 0.06499638498895635 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_ts | 24 | False | False | 0.5820680238659338 | 8.989801671030332 | 0.99080962863816 | 0.04805206836231867 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30_bnrecal | 24 | False | False | 0.4075061691992274 | 12.782552779242653 | 0.987646086292203 | 0.06432879394181013 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70_bnrecal | 24 | False | False | 0.0096250125532097 | 653.1016070614362 | 0.9929761349533962 | 0.044209004823537006 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30 | 24 | False | False | 0.4115465160969144 | 12.749615668071096 | 0.9916061783421141 | 0.04405388358201951 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_int8 | 24 | False | False | 0.014051719711645108 | 423.5298391143763 | 0.992296650436461 | 0.04584104402256091 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_ts | 24 | False | False | 0.16249520728754843 | 32.28638123018722 | 0.9926075073116744 | 0.03881932051265085 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50 | 24 | False | False | 0.015115651914101873 | 422.9599912335376 | 0.9909268772508807 | 0.0580560382659037 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30 | 24 | False | False | 0.11509259412186909 | 45.53524407250389 | 0.9910690782020483 | 0.046835090018571245 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50 | 24 | False | False | 0.2933002527664802 | 17.8075947719477 | 0.9896932519321566 | 0.0538777499773647 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_eager | 24 | False | False | 0.03698910569624845 | 160.42953470466804 | 0.9924726392384051 | 0.0447197012079713 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50_bnrecal | 24 | False | False | 0.01510898259903058 | 422.4590707332397 | 0.9930098994285698 | 0.04464515995165363 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_ts | 24 | False | False | 0.03533210581231886 | 172.23989817847774 | 0.9923493503043006 | 0.04659698757795584 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_int8 | 24 | False | False | 0.048520735425774696 | 252.24456918784085 | 0.9954094357673127 | 0.05627702989026038 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30_bnrecal | 24 | False | False | 0.11549657374506514 | 45.566710816810776 | 0.9901319866773612 | 0.051961369401030376 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned70 | 24 | False | False | 0.05128001453990179 | 101.42513860721688 | 0.9910030900961707 | 0.046833785260210405 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned70 | 24 | False | False | 0.17848970913878895 | 29.198722582195042 | 0.9917860652064746 | 0.042850224206608986 | checkpoint | None | /Users/shohan/green-ai-m1/data |

Source: `results/m1/session_2/*/summary.csv`, `*/environment.json`, `*/windows.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65 (data committed in `88fa7d7`)

## 13.4 Session 3

`void_log.json`, full verbatim:

```json
{
  "session": 3,
  "voids": []
}
```

Source: `results/m1/session_3/void_log.json` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

Per-condition table (session 3, 23 conditions, in `conditions` order from `session_log.json`):

| condition | windows | voided | thermal_flagged | gross_j_per_image_mean | images_per_s_mean | above_idle_fraction_mean | idle_power_w_mean | weights | quantized_engine | input_source_path |
|---|---|---|---|---|---|---|---|---|---|---|
| efficientnet_b0_fp32_ts | 24 | False | False | 0.5661284126517251 | 8.73822845943914 | 0.9897127603644182 | 0.050906322295971376 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_eager | 24 | False | False | 0.1591914909534202 | 30.580229963224586 | 0.9914125253013203 | 0.04183273693837364 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30_bnrecal | 24 | False | False | 0.11155307925838866 | 43.811926512646835 | 0.9887101404276679 | 0.055213831586430215 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_int8 | 24 | False | False | 0.014014664753115328 | 425.83181366399515 | 0.9917162969656018 | 0.0494645547085542 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned70 | 24 | False | False | 0.17098785943370887 | 28.613121984706304 | 0.9919120040085668 | 0.03958033180124505 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_ts | 24 | False | False | 0.15699824869482618 | 30.920127389089025 | 0.9917668882038067 | 0.04003684461257488 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_ts | 24 | False | False | 0.03519394134444335 | 173.57361563311332 | 0.9894081166923335 | 0.06468070701950598 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50 | 24 | False | False | 0.28257117831586637 | 17.406949101550314 | 0.9914357171207618 | 0.04212376384325837 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned70 | 24 | False | False | 0.04928469865610356 | 98.18829672957435 | 0.9904987691537528 | 0.046000170060617906 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70 | 24 | False | False | 0.00959456250762997 | 654.5842566201088 | 0.9921559661161337 | 0.04930941286502986 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_int8 | 24 | False | False | 0.048438134908063424 | 250.06674498053724 | 0.9953276770947362 | 0.056682171322274565 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned50 | 24 | False | False | 0.08091210819320983 | 60.01845148278276 | 0.9912224086271263 | 0.0426490087302549 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30 | 24 | False | False | 0.11149487379601464 | 43.65296132851501 | 0.9906848831717948 | 0.04531608605423298 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30 | 24 | False | False | 0.3937548469352077 | 12.511922138700665 | 0.9899974425887214 | 0.0492406756294104 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30_bnrecal | 24 | False | False | 0.023666378573000958 | 261.73112815652354 | 0.9920765068032438 | 0.04911965635192592 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70_bnrecal | 24 | False | False | 0.009602043947211618 | 654.3843114030248 | 0.9914095907709435 | 0.05400306072351978 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_eager | 24 | False | False | 0.5660426203003582 | 8.718638741380879 | 0.9887170916129915 | 0.055672615119905705 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30 | 24 | False | False | 0.023716994197516886 | 261.2251425394165 | 0.9928550003687284 | 0.0443031968638478 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_eager | 24 | False | False | 0.03690767250124424 | 160.71520686727663 | 0.9930378859671793 | 0.041334582388542304 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50 | 24 | False | False | 0.015083270431831415 | 422.0840809071501 | 0.9929553710897929 | 0.04487944119437397 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50_bnrecal | 24 | False | False | 0.2829999941096185 | 17.384817396156148 | 0.9902021764972418 | 0.04823566208768642 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50_bnrecal | 24 | False | False | 0.015050206636623313 | 423.89590684213437 | 0.9907778849371291 | 0.058857424770029795 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30_bnrecal | 24 | False | False | 0.39491222750304145 | 12.506052058081249 | 0.9914734313371709 | 0.04209739672582707 | checkpoint | None | /Users/shohan/green-ai-m1/data |

Source: `results/m1/session_3/*/summary.csv`, `*/environment.json`, `*/windows.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65 (data committed in `4042dcf`)

## 13.5 Session 4

`void_log.json`, full verbatim:

```json
{
  "session": 4,
  "voids": []
}
```

Source: `results/m1/session_4/void_log.json` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

Per-condition table (session 4, 23 conditions, in `conditions` order from `session_log.json`):

| condition | windows | voided | thermal_flagged | gross_j_per_image_mean | images_per_s_mean | above_idle_fraction_mean | idle_power_w_mean | weights | quantized_engine | input_source_path |
|---|---|---|---|---|---|---|---|---|---|---|
| resnet18_pruned70_bnrecal | 24 | False | False | 0.009618385930430056 | 652.693653031009 | 0.9830940370770705 | 0.1062641472761081 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70 | 24 | False | False | 0.00965429029679808 | 652.8131748466703 | 0.9914862887672156 | 0.05370687442177171 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50_bnrecal | 24 | False | False | 0.015049360747961782 | 422.08287875743423 | 0.992411310057941 | 0.04824287594244804 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned70 | 24 | False | False | 0.17211476725889596 | 28.922538301973866 | 0.9883300688679149 | 0.05814148730197813 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30 | 24 | False | False | 0.39274310494046805 | 12.824895830574183 | 0.9908882548806094 | 0.045862957755385125 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_int8 | 24 | False | False | 0.04864409247852821 | 247.7308279172675 | 0.9924575919998994 | 0.09095280199091905 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50 | 24 | False | False | 0.015187283316613487 | 422.21497151726356 | 0.9920768866473151 | 0.05083539112044575 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30_bnrecal | 24 | False | False | 0.3958069578814762 | 12.77131055600259 | 0.9915781638321348 | 0.04260301867879031 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned70 | 24 | False | False | 0.049274593133909445 | 100.0018038718805 | 0.9920321724793426 | 0.039253257351120736 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_int8 | 24 | False | False | 0.014023280775108572 | 425.95556685910304 | 0.9914238610517757 | 0.05126000109310192 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30 | 24 | False | False | 0.023785933702408637 | 261.1986287866631 | 0.9908467435885185 | 0.05690222522898912 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_ts | 24 | False | False | 0.15749050422759064 | 31.71063291815593 | 0.9910966074475088 | 0.04447387980480986 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_eager | 24 | False | False | 0.1614593085214862 | 30.932842553191925 | 0.9886690052986911 | 0.056785040822652656 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30_bnrecal | 24 | False | False | 0.023796915561434016 | 260.5543246862274 | 0.9921802133268472 | 0.04852132537128419 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50 | 24 | False | False | 0.28360122544855704 | 17.767977112512053 | 0.990868130740897 | 0.046014898202584816 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30_bnrecal | 24 | False | False | 0.1112896073824542 | 44.60518681759517 | 0.9905031098731307 | 0.04717433341197791 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_ts | 24 | False | False | 0.03526318512938475 | 173.8681136430236 | 0.9888218774051338 | 0.0685335253929099 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned50 | 24 | False | False | 0.08064670931991613 | 61.32178347174187 | 0.9914029011487091 | 0.042530378061997505 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_eager | 24 | False | False | 0.03693103890035859 | 161.00845040590428 | 0.9918530823112155 | 0.048475359320336316 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_eager | 24 | False | False | 0.5709727287244813 | 8.839169486171507 | 0.9901643401752521 | 0.049617623187471586 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50_bnrecal | 24 | False | False | 0.2832823380634464 | 17.736009755826295 | 0.9905181939277359 | 0.04765817589092941 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30 | 24 | False | False | 0.11137362541753038 | 44.56019987630204 | 0.9910022703635721 | 0.044677240272215965 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_ts | 24 | False | False | 0.5633176587484383 | 8.950273617007744 | 0.9888574709083036 | 0.05615608806750229 | checkpoint | None | /Users/shohan/green-ai-m1/data |

Source: `results/m1/session_4/*/summary.csv`, `*/environment.json`, `*/windows.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65 (data committed in `f1085df`)

## 13.6 Session 5

`void_log.json`, full verbatim:

```json
{
  "session": 5,
  "voids": []
}
```

Source: `results/m1/session_5/void_log.json` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

Per-condition table (session 5, 23 conditions, in `conditions` order from `session_log.json`):

| condition | windows | voided | thermal_flagged | gross_j_per_image_mean | images_per_s_mean | above_idle_fraction_mean | idle_power_w_mean | weights | quantized_engine | input_source_path |
|---|---|---|---|---|---|---|---|---|---|---|
| efficientnet_b0_pruned50 | 24 | False | False | 0.29221962240743254 | 17.787018781853 | 0.9900630676876786 | 0.051648014927141946 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30_bnrecal | 24 | False | False | 0.023612338925459112 | 262.0058463860084 | 0.9922080621473373 | 0.04823529661029944 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned50 | 24 | False | False | 0.08356204677364394 | 62.31738252537185 | 0.9916664566826582 | 0.04340998588883293 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30_bnrecal | 24 | False | False | 0.41091036193242503 | 12.766344978789126 | 0.991946041962923 | 0.042240130531548875 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70_bnrecal | 24 | False | False | 0.009656202217501927 | 648.412660641393 | 0.9924823838152533 | 0.047081841141066255 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned70 | 24 | False | False | 0.05116664437627273 | 101.42736521181499 | 0.9916355678790197 | 0.043427750953657425 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_eager | 24 | False | False | 0.16612653306009362 | 31.589212924510754 | 0.9915226256115494 | 0.04448132865124947 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_ts | 24 | False | False | 0.5876985880335709 | 8.940170547512484 | 0.9843987870403126 | 0.08200717711978302 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_int8 | 24 | False | False | 0.014083648976001678 | 422.119288489925 | 0.9916224813681976 | 0.04982260139190214 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30 | 24 | False | False | 0.1167992980993103 | 45.21028952080668 | 0.9910850608311265 | 0.047093045078286495 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70 | 24 | False | False | 0.00971323596439987 | 648.3797733007443 | 0.9920552163366506 | 0.05005734576114259 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_int8 | 24 | False | False | 0.0486866500526394 | 249.6596725826161 | 0.9944608923530288 | 0.06744025943072807 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_eager | 24 | False | False | 0.03707168935970626 | 160.5696788236698 | 0.9899869691622742 | 0.05972246274853755 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30_bnrecal | 24 | False | False | 0.1164533025213757 | 45.434298991289786 | 0.9907579857218878 | 0.048961657172329046 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_eager | 24 | False | False | 0.5935389389934221 | 8.879792671326369 | 0.9922881260361688 | 0.04061205658308173 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_ts | 24 | False | False | 0.03543968570018699 | 172.0866739844358 | 0.9930440242592921 | 0.04249430280361874 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_ts | 24 | False | False | 0.16539247079631833 | 32.07062699430192 | 0.9918406230125305 | 0.043312075670023174 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50 | 24 | False | False | 0.015158433939837651 | 422.21657266554826 | 0.9932580738119273 | 0.04318097783025751 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30 | 24 | False | False | 0.023772148918407263 | 261.9886326299663 | 0.9924071691932604 | 0.04732453769154012 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned70 | 24 | False | False | 0.18040015531445133 | 29.121673329439368 | 0.9902362055243776 | 0.05130147953652552 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30 | 24 | False | False | 0.4125762040034851 | 12.771441032221716 | 0.9924922114890723 | 0.039586489777214434 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50_bnrecal | 24 | False | False | 0.015181142463400077 | 419.5555831270423 | 0.99301313692372 | 0.04453759414016588 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50_bnrecal | 24 | False | False | 0.2980792888673416 | 17.709735421695008 | 0.9915587022114656 | 0.04456813041986101 | checkpoint | None | /Users/shohan/green-ai-m1/data |

Source: `results/m1/session_5/*/summary.csv`, `*/environment.json`, `*/windows.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65 (data committed in `8c6e194`)

## 13.7 Session 6

`void_log.json`, full verbatim:

```json
{
  "session": 6,
  "voids": []
}
```

Source: `results/m1/session_6/void_log.json` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

Per-condition table (session 6, 23 conditions, in `conditions` order from `session_log.json`):

| condition | windows | voided | thermal_flagged | gross_j_per_image_mean | images_per_s_mean | above_idle_fraction_mean | idle_power_w_mean | weights | quantized_engine | input_source_path |
|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_small_pruned30_bnrecal | 24 | False | False | 0.11264322508609254 | 45.284083349338495 | 0.9909544489591404 | 0.046166111444051514 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30 | 24 | False | False | 0.02371306403078945 | 260.26169629665884 | 0.9920510079904534 | 0.049079677982499806 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30 | 24 | False | False | 0.39930716615250844 | 12.980761280345314 | 0.9169280371400265 | 0.4336073156119439 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70_bnrecal | 24 | False | False | 0.009646966125821763 | 654.900114616383 | 0.9935082835508666 | 0.04112588751859477 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_eager | 24 | False | False | 0.03684509180112102 | 161.41498879560356 | 0.9953414949312099 | 0.02773746743018585 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_int8 | 24 | False | False | 0.014043917746522581 | 428.3853041699024 | 0.9923665312144814 | 0.0459307462738191 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned30 | 24 | False | False | 0.11304235266149232 | 45.26180461612698 | 0.9912673332389943 | 0.04471016594181171 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_ts | 24 | False | False | 0.5727022400545553 | 9.046675164663089 | 0.9783769188155182 | 0.11157419242570579 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned30_bnrecal | 24 | False | False | 0.023621802784445985 | 261.513267015394 | 0.9945371308380565 | 0.03377774509036702 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_ts | 24 | False | False | 0.15858259841669947 | 32.71160600471624 | 0.9929155865509968 | 0.03678317429391649 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned50 | 24 | False | False | 0.08112854865451678 | 63.030221856757095 | 0.9942448959466537 | 0.02945510591179776 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50_bnrecal | 24 | False | False | 0.2852694724931134 | 18.130585778517172 | 0.9954024775672139 | 0.02382005400820232 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned70 | 24 | False | False | 0.17362836887790478 | 29.63140332427505 | 0.9946462496499934 | 0.027549019255941113 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned30_bnrecal | 24 | False | False | 0.39632078216365935 | 13.045368703675969 | 0.9936038237544236 | 0.033043359013583684 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned70 | 24 | False | False | 0.009639065631827025 | 657.9896117348769 | 0.9948861199313928 | 0.03247511277820972 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_pruned50 | 24 | False | False | 0.2847294463833314 | 18.127331901939264 | 0.9927870066835303 | 0.03735328595196481 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_pruned70 | 24 | False | False | 0.04982176934578964 | 102.29715048054334 | 0.9945108797763303 | 0.028007583084147192 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_fp32_ts | 24 | False | False | 0.03517704825899872 | 174.4121637274776 | 0.9953168860146029 | 0.028760484404191843 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| resnet18_int8 | 24 | False | False | 0.04868952506435753 | 252.48072101922486 | 0.996368314645353 | 0.04473870521341635 | checkpoint | qnnpack | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50 | 24 | False | False | 0.015111026881514406 | 426.829962029455 | 0.9941373634991654 | 0.03785607100583131 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| mobilenet_v3_small_fp32_eager | 24 | False | False | 0.16127702667453675 | 31.93689975815197 | 0.9893904195664079 | 0.05466775024543302 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |
| resnet18_pruned50_bnrecal | 24 | False | False | 0.015051521078636432 | 426.95803596796355 | 0.9887534561224358 | 0.072219044724401 | checkpoint | None | /Users/shohan/green-ai-m1/data |
| efficientnet_b0_fp32_eager | 24 | False | False | 0.5710170873167622 | 9.06498951231784 | 0.9922369582918853 | 0.04018532137959177 | seeded random weights (seed 2026), timing only, as x86 pilot.py | None | /Users/shohan/green-ai-m1/data |

Source: `results/m1/session_6/*/summary.csv`, `*/environment.json`, `*/windows.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65 (data committed in `a2c98e3`)

## 13.8 Combined table across sessions (computed from the above; script inline)

This table is **computed from the per-session tables in 13.2-13.7 above**, not copied from a single
repo file. For each of the 23 conditions, the session-1 rerun (`efficientnet_b0_pruned50_bnrecal_rerun`)
is matched to the base condition name `efficientnet_b0_pruned50_bnrecal` for all 4 other sessions, so
every row has n=6.

```python
import json, csv, statistics

def base_name(cond):
    return cond[:-6] if cond.endswith('_rerun') else cond

conds_canon = []
seen = set()
for i in range(1, 7):
    slog = json.load(open(f'results/m1/session_{i}/session_log.json'))
    for c in slog['conditions']:
        b = base_name(c)
        if b not in seen:
            seen.add(b)
            conds_canon.append(b)

per_cond = {c: {'j': [], 'ips': []} for c in conds_canon}
for i in range(1, 7):
    slog = json.load(open(f'results/m1/session_{i}/session_log.json'))
    for c in slog['conditions']:
        b = base_name(c)
        with open(f'results/m1/session_{i}/{c}/summary.csv') as f:
            row = next(csv.DictReader(f))
        per_cond[b]['j'].append(float(row['gross_j_per_image_mean']))
        per_cond[b]['ips'].append(float(row['images_per_s_mean']))

for c in sorted(conds_canon):
    j = per_cond[c]['j']
    ips = per_cond[c]['ips']
    n = len(j)
    mean_j = statistics.mean(j)
    sd_j = statistics.stdev(j) if n > 1 else 0.0
    cv = (sd_j / mean_j * 100) if mean_j else 0.0
    mean_ips = statistics.mean(ips)
    print(f'{c} | n={n} | mean_J={mean_j:.6f} | sd_J={sd_j:.6f} | cv%={cv:.3f} | mean_img_s={mean_ips:.4f}')
```

Output:

| condition | n | mean_J_per_img | sd_J_per_img | cv_pct | mean_img_per_s |
|---|---|---|---|---|---|
| efficientnet_b0_fp32_eager | 6 | 0.579824 | 0.012108 | 2.088 | 8.8582 |
| efficientnet_b0_fp32_ts | 6 | 0.577189 | 0.011541 | 2.000 | 8.9131 |
| efficientnet_b0_int8 | 6 | 0.014080 | 0.000094 | 0.665 | 424.7280 |
| efficientnet_b0_pruned30 | 6 | 0.404236 | 0.010158 | 2.513 | 12.7329 |
| efficientnet_b0_pruned30_bnrecal | 6 | 0.403930 | 0.009677 | 2.396 | 12.7342 |
| efficientnet_b0_pruned50 | 6 | 0.288650 | 0.005635 | 1.952 | 17.7313 |
| efficientnet_b0_pruned50_bnrecal | 6 | 0.290104 | 0.007213 | 2.486 | 17.7107 |
| efficientnet_b0_pruned70 | 6 | 0.175571 | 0.003835 | 2.184 | 29.0349 |
| mobilenet_v3_small_fp32_eager | 6 | 0.163484 | 0.003403 | 2.082 | 31.3031 |
| mobilenet_v3_small_fp32_ts | 6 | 0.161179 | 0.004041 | 2.507 | 31.8756 |
| mobilenet_v3_small_pruned30 | 6 | 0.113897 | 0.002260 | 1.984 | 44.8366 |
| mobilenet_v3_small_pruned30_bnrecal | 6 | 0.114143 | 0.002646 | 2.318 | 44.8854 |
| mobilenet_v3_small_pruned50 | 6 | 0.082306 | 0.001685 | 2.048 | 61.7644 |
| mobilenet_v3_small_pruned70 | 6 | 0.050477 | 0.001170 | 2.318 | 100.5540 |
| resnet18_fp32_eager | 6 | 0.037037 | 0.000229 | 0.620 | 160.3669 |
| resnet18_fp32_ts | 6 | 0.035368 | 0.000234 | 0.660 | 172.6795 |
| resnet18_int8 | 6 | 0.048677 | 0.000224 | 0.459 | 249.7400 |
| resnet18_pruned30 | 6 | 0.023826 | 0.000223 | 0.937 | 260.1270 |
| resnet18_pruned30_bnrecal | 6 | 0.023775 | 0.000256 | 1.077 | 260.3441 |
| resnet18_pruned50 | 6 | 0.015212 | 0.000201 | 1.318 | 419.4715 |
| resnet18_pruned50_bnrecal | 6 | 0.015150 | 0.000160 | 1.058 | 419.8858 |
| resnet18_pruned70 | 6 | 0.009669 | 0.000059 | 0.615 | 652.2040 |
| resnet18_pruned70_bnrecal | 6 | 0.009657 | 0.000069 | 0.717 | 651.5527 |


Source: computed from `results/m1/session_{1..6}/*/summary.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65
(script above, run on this commit's data)

---

## 13.9 Session 1 idle-power difference — data only, no explanation

Session 1's mean `idle_power_w_mean` across its 23 conditions is 0.136669 W, roughly 2.3-2.8x
higher than every other session (0.048-0.059 W, see 13.1). This is reported as an observed fact
only. No cause is identified or claimed here.

Source: `results/m1/session_{1..6}/*/summary.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65
