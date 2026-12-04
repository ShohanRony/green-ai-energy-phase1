# 00. Guide update — M1 replication has been run

**Read this file FIRST**, before `11_m1_design_and_protocol.md` through `16_x86_vs_m1_comparison.md`
and before touching the existing draft. This is an addendum to `bohrium_paper_guide.md` (Part A,
rule 7 of that guide said the M1 replication had not been run — that is now out of date). All
content below is sourced from the repo (`green-ai-energy-phase1`) at commit
`2044c1cecf3db09cbb8b2533fb24889f87d7fb65` except where marked as an instruction to you (Bohrium).
No location or address is given anywhere in this file; the M1 machine is "a borrowed MacBook Air
M1".

Same rules as `bohrium_paper_guide.md` Part A still apply in full: no invented numbers, every
number sourced to a named file (now files 11-16 in this set, in addition to the original repo
pack), citations only from uploaded PDFs, report results as they are (including the ones that
don't flatter the M1 replication), exploratory stays exploratory (the FP32 speed diagnostic in
file 15 is unregistered interpretation, not confirmatory data), and the author approves each
section before the next.

---

## 1. What changed

**The M1 replication has now been RUN.** Replace every `[M1 RESULTS PENDING]` placeholder in the
existing draft with results from files `11_m1_design_and_protocol.md` through
`16_x86_vs_m1_comparison.md`. **`[P1 WALL-METER PENDING]` stays pending** — nothing in this update
touches the wall-meter check; do not remove or resolve that placeholder.

Six M1-CPU sessions (seeds 4001-4006) were collected under the frozen measurement code tagged
`m1-measurement-v3`, 23 conditions per session (not 24 — `mobilenet_v3_small` INT8 is structurally
excluded on M1 under qnnpack; see file 11, section 11.4). The registered H2 analysis (same R
scripts as x86, path-only differences, proven by diff in file 14) was run on the M1 data. Headline:
the primary gap replicates on M1 (exp(d) = 1.83×, vs 2.28× on x86), but architecture dependence,
the eager-vs-TorchScript baseline-runtime effect, and the INT8 energy benefit are all
platform-dependent — see file 16 for the full side-by-side table and the author's own
AUTHOR/REVIEW NOTE interpretation.

---

## 2. Manuscript parts that must change

Per `bohrium_paper_guide.md` Part E's section ordering:

- **Highlights** — add the M1 replication result (the gap replicates, with a weaker/different
  architecture ordering) if the venue's submission format includes highlights.
- **Abstract** — replace any M1-pending language; the one-sentence message in Part B of the
  existing guide ("roughly 2.3× the energy their MAC reduction implies... depended strongly on the
  architecture") is an x86-only finding; the abstract should now state that this replicates on a
  second, architecturally different platform, with the gap size and architecture-dependence both
  platform-sensitive.
- **Contributions, in the Introduction** — contribution 2 in the existing guide's Part B
  ("evidence that the gap is... architecture-dependent") needs a platform qualifier: the gap
  direction replicates, but which architecture shows the largest/smallest gap is **not** the same
  on M1 as on x86 (file 16, per-architecture slopes: x86 ranks resnet18 > efficientnet_b0 >
  mobilenet_v3_small; M1 ranks mobilenet_v3_small > efficientnet_b0 > resnet18 — nearly reversed).
- **Section 3 (Methods)** — add an M1 methods subsection (parallel to 3.1-3.8 in the existing
  guide's Part E), covering hardware/software (file 11, 11.2), the powermetrics instrument and
  timing model (11.3), windows/thermal/void rules and the 23-condition design (11.4), and the code
  version history (11.5, tags v1/v2/v3 and what each fixed).
- **Section 4.8** — in the current manuscript the M1 placeholder is Section 4.8 ("Replication on
  Apple silicon and the wall-meter check": `[M1 RESULTS PENDING]`); the original guide called it 4.7. Replace it with the M1 results: primary test, mixed-model
  cross-check, per-architecture slopes and common-slope test, D2r1, D3r1, INT8 ratios,
  deployability (only resnet18 INT8 meets the rule on M1), the A13 window-shift sensitivity (14.7)
  and the exploratory chance-excluded d (14.8, exploratory, as on x86) (files 14, 15, 16).
- **Discussion** — add platform/backend dependence as a discussed mechanism, using the
  AUTHOR/REVIEW NOTE in file 16 section 16.2 verbatim as the author's own stated interpretation
  (quote it, do not paraphrase it into something stronger than "plausible, not tested").
- **Limitations** — "M1 replication pending" (existing guide, section 6 list) is no longer true;
  remove it and add in its place: the M1 deviations (two voided launch attempts before the real
  sessions, files 12.1-12.2 and 12.6), the backend-availability finding as an unresolved
  interpretive mechanism rather than a tested cause (file 15.4, file 16.2), and the one real
  structural asymmetry versus x86 (`mobilenet_v3_small` INT8 cannot run on M1 at all, not just "not
  deployable" — a hard failure, file 15.2).
- **Conclusion** — add one sentence noting cross-platform replication of the primary direction,
  with the platform-dependence caveat; no new numbers beyond what's already stated in Results.
- **Data availability tags** — the M1 session data, analysis outputs, deviation notes, and
  diagnostic are all in the same GitHub repository as the x86 data (commits listed throughout files
  11-16); update the data-availability statement to say the M1 data is included, not pending.

---

## 3. Correction to the existing draft: x86 `fp32_eager` weights

**If any sentence in the existing draft says the x86 `fp32_eager` condition ran "the same weights"
as `fp32_ts` (i.e., implies both baseline-runtime conditions used the trained checkpoint), that
sentence is wrong and must be corrected.**

Evidence, quoted verbatim from `pilot.py` (the x86 CPU-block measurement script):

```python
        import torch, torchvision
        from torchvision import transforms
        torch.manual_seed(2026); random.seed(2026); torch.set_num_threads(a.threads)
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        from train_baseline import build_model
        if a.checkpoint:
            try:
                model=torch.jit.load(a.checkpoint,map_location='cpu')  # self-contained: FP16/pruned/INT8 Stage 2 checkpoints
            except RuntimeError:
                model=build_model(a.arch)  # plain state_dict: needs the matching architecture rebuilt first
                model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True))
        else:
            model=build_model(a.arch)
```

Source: `pilot.py` lines 584-596 @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

The `fp32_eager` condition passes **no `--checkpoint`** argument (it is the one condition with no
checkpoint file, matching the M1 design in file 11, 11.4). So it takes the `else: model=build_model(a.arch)`
branch — a freshly constructed model with **PyTorch's seeded-random initialisation**
(`torch.manual_seed(2026)` at line 585, called unconditionally before `build_model`, for every
condition), not the trained checkpoint. `fp32_ts`, by contrast, passes `--checkpoint`, hits the
`if a.checkpoint:` branch, and loads the real trained TorchScript module.

**What this means for any sentence using "the same weights":** `fp32_eager` is a **timing-only**
condition — it measures the energy/latency cost of eager-mode dispatch versus TorchScript dispatch
for the same architecture and the same (seeded, reproducible, but untrained) weight values. It is
**not** a measurement of the trained model running in eager mode, and its accuracy is chance-level
(confirmed directly for M1's mirrored design in file 12, section 12.2: `resnet18`,
`mobilenet_v3_small`, `efficientnet_b0 fp32_eager` scored 0.1000, 0.1010, 0.0840 — chance for 10
classes — while `fp32_ts` on the same architectures scored in the 86-93% range). The M1 code was
deliberately written to mirror this exact x86 design (file 11, tag `m1-measurement-v3`; file 12,
section 12.2(b)-(c)), so this correction applies identically to both platforms' `fp32_eager`
condition.

Any text in the existing draft's Section 3 (Methods, compression states) or Section 4.3 (Baseline
runtime, D2r1) that describes `fp32_eager` as running "the trained model in eager mode" or "the
same weights as fp32_ts" needs to be rewritten to describe it as a seeded-random-weight,
timing-only condition, as above.

---

## 3b. Corrections made after first review (2026-12-03)

- File 16 M1 INT8 rows previously showed J/image values by mistake; they now show the registered
  Table-4 ratios (resnet18 1.376325; efficientnet_b0 0.024398). Use only these.
- efficientnet_b0 INT8 FAILS the 99% rule on M1 (98.020%); there is no tolerance in the rule.
- The voided v2 attempt ran on synthetic fallback input (12.6). It is void and unused.
- New: 14.7 A13 pre-registered +/-25 ms sensitivity (computed 2026-12-03); 14.8 exploratory
  chance-excluded d for M1.
- The x86 file `d_excluding_chance_cells.txt` cited in the manuscript is not in the repo; flag it
  for the author, do not invent its contents.

## 4. Rules reminder (same as `bohrium_paper_guide.md` Part A)

No invented numbers or results. Every number in files 11-16 already carries a `Source:` line —
copy that sourcing convention into the manuscript's comments, same as for the original x86 pack.
Exploratory stays exploratory: the FP32 speed diagnostic (file 15.4) is headed "UNREGISTERED
DIAGNOSTIC: interpretation only" and must stay out of the confirmatory Results subsections; it
belongs in Discussion, framed as the author's own stated "plausible (not tested) mechanism" (file
16.2), not as a tested finding. Do not move it into Section 4 (Results).
