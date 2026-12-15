# HANDOFF — BENIN Fongbe Tonal ASR (updated 2026-11-25 02:50 +08)

## UPDATE 2026-12-08 13:35 +08: v5b Colab CLI launcher ready, NOT started

- Run in the user's terminal: `bash colab/start_v5b_cli.sh` (default L4). It creates session `v5b`, uploads `~/.kaggle/access_token`, runs `colab drivemount` (user approval), then `colab exec` of `colab/fongbe_v5b_cli.ipynb` in the background; log `colab/run_v5b/exec.log`; releases the VM after the last cell. Re-running resumes from Drive.
- CLI notebook (`build_notebook.py v5 v5b cli`): token from file instead of Colab secrets, no Drive API purge; replaced checkpoints are truncated before deletion. Checkpoint swap tested locally; not yet run on Colab.
- `colab usage` at 13:20: 88.33 units, 2.73/hr from 1 other active L4 session (`gpu-l4-s-ase1b0-6yl45ot82k0b`, not started by this work; not touched).

## UPDATE 2026-12-08 13:20 +08: rank 204; v5b not started

- Leaderboard (user screenshot): us 0.095197475, rank 204, 9 submissions. Rank 1 AminKaka 0.059944061, rank 10 0.065628842.
- Drive `fongbe_v5b_colab/` holds only the notebook (no train.log, no checkpoints): v5b has not trained.
- Beating rank 1 needs 37% lower error in under 6 days (deadline 2026-12-13 22:00 UTC): not realistic. Aim: best own score with one verified frugal submission.

## UPDATE 2026-11-30 13:35 +08: upgraded v5b ready, NOT started

- Private dataset `sohaibashah/fongbe-v3-code` re-versioned with the new trainer (other files unchanged).
- Notebook `colab/fongbe_v5b_colab.ipynb` (`build_notebook.py v5 v5b`): warm start from v4, 12,000 steps, effective batch 32 (T4: 4 x 8), lr 2.5e-5, warmup 600, eval every 1000, dropout 0.1, layerdrop 0.05, SpecAugment 0.075 time / 0.05 feature, gain/noise, religious weight 1.8, InterCTC 0.3 on layers 8 and 16; run folder `MyDrive/fongbe_v5b_colab/`.
- max_seconds stays 15: the filtered uncertain list has no clip over 15 s, so raising it adds only 48 clips.
- About 3.1 epochs (122k weighted clips per epoch). Time estimate about 20+ T4 hours (extrapolated from v4).
- Local check (full CSVs, 20 layers frozen, 1 step): v4 baseline reliable (8 clips only) and uncertain150 weighted sylWER 0.2432, unweighted 0.2369; uncertain old score 0.2010 matches v4's log (0.2009). Unfrozen training at batch 4 with InterCTC on a T4 is untested.
- Do not resume the plain v5 notebook with the new trainer: its best-score scale changed.

## UPDATE 2026-11-30 13:30 +08: external audit checked, trainer fixes applied (uncommitted, not yet on Kaggle/Colab)

v4 error audit (`scripts/audit_errors.py`, 400 reliable + 300 uncertain >15 s, clean LM a0.5 b1.0 beam64; summary `models/audit/v4_errors_summary.txt`; RTF not measured):
- sylWER 0.1362 / 0.2549; sqrt(N)-weighted per-utterance WER 0.1336 / 0.2682.
- Reliable errors: letters 31.6%, deletions 20.3%, tone-only 35.2% (hyp unmarked 17.8, ref unmarked 13.9, both marked 3.5), insertions 12.9%.
- Blank-penalty sweep -1..+2: best change within 0.001 on one domain and worse on the other. No gain.

Facts found:
- **SpecAugment was never active in v4** (`apply_spec_augment=false` in the config), and dropout/layerdrop were 0.
- Clips >15 s: reliable 0.2 h, religious ~0 h, uncertain 28.7 h.
- Unmarked-syllable share: reliable 0.533, religious 0.516, uncertain 0.546.
- All 9 religious books were trained on by v2/v4, so a held-out-book score from a warm start is contaminated.
- The full LM (`models/lm/fongbe_3gram.arpa`) corpus includes 100% of uncertain transcripts.
- Licences (HF, 2026-11-30): mms CC-BY-NC (not allowed); omniASR-CTC-300M/1B Apache-2.0; AfriHuBERT "cc" (unspecified), AfriHuBERT-xlarge Apache-2.0.
- Rules allow "automatic filtering and weighting" of uncertain data; **relabelling is not mentioned: ask the organisers first.**

`scripts/train_w2v_bert.py` (smoke test + resume passed on the RTX 4050, 20 layers frozen):
- Always: padded frames trimmed in evaluate; selection on sqrt(N)-weighted syllable WER; step-0 baseline eval on warm start; held-out long uncertain clips excluded from training; val threshold fixed at 15 s.
- New flags, default off: --dropout --layerdrop --mask_feature_prob --augment --religious_weight --inter_ctc_weight --rel_val_books. --mask_time_prob now really masks.
- Not done: EMA, re-toning script, clean-only LM, vocab change.
- Selection scores are not comparable with v4's logged 0.1646.

## UPDATE 2026-11-28 12:30 +08: v5 notebook built, run NOT started

- `colab/fongbe_v5_colab.ipynb` (`.venv/bin/python colab/build_notebook.py v5`): warm start from Drive `fongbe_v4_colab/best_model`, same data, 6,000 steps, lr 2e-5, run folder `MyDrive/fongbe_v5_colab/`, outputs `sub_w2v_bert_v5_*.csv`; kenlm now installed from the GitHub archive (untested on Colab).
- Why: v4 was still improving at its last eval (fast val 0.1662 at step 5500, 0.1646 at 6000). Gain from v5 is not guaranteed.
- Compare v5 against v4 fast val 0.1646 and full val 0.1334 (the fresh run saves its first eval as "best" even if worse than v4).
- Needs about 5 h of T4 GPU for training plus test inference, and about 12 GB free on Drive.
- Committed earlier work: `26c871a` on branch `v4-training-and-frugal-int8` (not pushed). v5 changes are uncommitted.

## UPDATE 2026-11-28 12:05 +08: compressed system scores 0.095808295 on Zindi

- User uploaded `289C3Vfc` = 0.095808295 (taken to be `sub_w2v_bert_v4_int8_lm_beam64.csv`; file name not shown in the screenshot). vs `axhpAiDq` (PyTorch v4) 0.095197475: +0.00061 (+0.64% relative). Submissions 9/100.
- Final selection: page asks for 2, only `axhpAiDq` ticked. Second: `289C3Vfc` (the only submission from a system checked against the frugality limits). User confirmed both selected and saved (`axhpAiDq`, `289C3Vfc`).

## UPDATE 2026-11-28 08:20 +08: INT8 test submission generated, NOT submitted

- File `submissions/v4/sub_w2v_bert_v4_int8_lm_beam64.csv` (9407 rows, verifier PASS, same ID order as Test.csv, no empty targets). System `models/w2v_bert_v4_onnx2/system`, LM `models/lm/fongbe_3gram.arpa`, alpha 0.5, beta 1.0, beam 64.
- Run time 6 h 49 min (01:27:39 to 08:16:42), 4 single-thread processes on 2 physical cores; not an RTF measurement. Frugality figures stay RTF 0.737, 623.7 MB, 1.003 GB (60 clips).
- Against the submitted PyTorch file `sub_w2v_bert_v4_lm_beam64.csv` (`axhpAiDq`, 0.095197475): 81.9% of rows identical, syllable disagreement 1.21% (difference between the two outputs, not an error rate).
- Local validation (see 01:00 block): weighted syllable WER 0.1973 INT8 vs 0.1953 PyTorch.
- Submitting to Zindi needs the user's approval.

## UPDATE 2026-11-28 01:20 +08: INT8 test submission being generated

- `bash scripts/run_int8_test.sh` (48 chunks, 4 single-thread processes, resumable: re-run it after an interruption). Optimized system `models/w2v_bert_v4_onnx2/system`, LM α=0.5 β=1.0 beam 64 (same decoding as `axhpAiDq`).
- Output: `submissions/v4/sub_w2v_bert_v4_int8_lm_beam64.csv`; progress in `submissions/v4/int8_run.log`. **Do not submit without asking the user.**

## UPDATE 2026-11-28 01:00 +08: v4 now passes all three frugality limits locally

| Metric (15/60 test clips, `measure_frugality.py`) | first INT8 build | optimized (`models/w2v_bert_v4_onnx2/system`) | limit |
|---|---|---|---|
| size incl. LM | 891.6 MB | **623.7 MB** | 1000 MB |
| RTF, one core | 1.51 (15 clips) | **0.737** (60 clips) | 1.0 |
| peak memory | 2.176 GB | **1.003 GB** | 2 GB |

- Changes: pointwise and adapter convolutions rewritten as Linear so they quantize, and a cheaper relative-position bias (`scripts/onnx_patches.py`; logits match the original within 3e-5); graph fused offline and loaded with optimisations off; NumPy front end `src/fbank.py` (matches the transformers features within 1e-5 on 200 clips).
- Build: `scripts/export_onnx.py --model_dir models/w2v_bert_v4_colab/best_model --out models/w2v_bert_v4_onnx2`. Report: `models/frugal_check/report_v2_test60.json`.
- Accuracy (200 reliable + 150 uncertain clips, weighted syllable WER, LM α=0.5 β=1.0 beam 64): PyTorch 0.1953, first INT8 0.1964, optimized INT8 **0.1973** (+1.0% relative; greedy 0.2138 -> 0.2151). Log `models/frugal_check/eval_int8_v2.log`.
- Not checked: network-cut run (needs root), other hardware, the full test set. Longest test clip is 16.2 s.
- The submitted file `axhpAiDq` came from the PyTorch model, not this compressed system.
- Old build `models/w2v_bert_v4_onnx/` and both `fp32/` folders (2.3 GB each) are no longer needed.

## UPDATE 2026-11-27 23:40 +08: v4 frugality check (INT8 ONNX): size OK, speed and memory FAIL

- Build: `scripts/export_onnx.py --model_dir models/w2v_bert_v4_colab/best_model --out models/w2v_bert_v4_onnx` (MatMul/Gemm INT8, per channel, reduce_range; ONNX matched PyTorch before quantizing). Inference: `scripts/infer_onnx.py` (no PyTorch). Accuracy: `scripts/eval_onnx.py`, log `models/frugal_check/eval_int8.log`.
- `measure_frugality.py`, 15 test clips (122.6 s), WSL on Ryzen 7 7435HS (AVX2), network not cut; report `models/frugal_check/report_test15.json`:

| Metric | Measured | Limit |
|---|---|---|
| size (incl. 3-gram ARPA) | 891.6 MB | 1000 MB: OK |
| RTF, one core | **1.51** | 1.0: FAIL |
| peak memory | **2.176 GB** | 2 GB: FAIL |

- A 60-clip run did not finish within 590 s. Model load is about 7 s and imports about 6 s (counted in RTF).
- Time per op on an 11 s clip: DynamicQuantizeMatMul 4.9 s, Conv (fp32) 2.3 s, Einsum 2.2 s. Beam-64 decoding is negligible (<0.1 s).
- INT8 accuracy cost (first 200 reliable + 150 uncertain eval clips, syllable WER, weighted): greedy 0.2138 -> 0.2153; LM α=0.5 β=1.0 beam 64 0.1953 -> **0.1964** (+0.6% relative). Reference is PyTorch fp16 on the same clips.
- Ideas, untested: rewrite the pointwise convolutions as MatMul so they quantize (88.8M conv params are fp32); load a pre-optimized graph / disable prepacking to cut memory; last resort, drop encoder layers or distil to a smaller model.

## UPDATE 2026-11-27 23:00 +08: decoder re-tune for v4 (small gain, no new file made)

- Eval: 400 reliable held-out clips + 300 held-out uncertain clips over 15 s (a new sample, since all audio is local). LM `models/lm_tuning/fongbe_3gram_noheldout_v4.arpa` excludes those sentences. Weighted syllable WER, lower is better:

| v4 decoding | reliable | uncertain | weighted |
|---|---|---|---|
| greedy | 0.1569 | 0.2630 | 0.2084 |
| α=0.5, β=1.0, beam 64 (current, `axhpAiDq`) | 0.1362 | 0.2549 | 0.1938 |
| α=0.2, β=0.5, beam 64 (best) | 0.1364 | 0.2532 | 0.1931 |

- Gain 0.37% relative, likely within noise. v2 on the same sets: best 0.2030 at α=0.5, β=1.0, beam 64.
- Logs: `models/lm_tuning/grid_*.log`, `grid_results_w2v_bert_{v4_colab,v2_religious}.csv`. RTF not measured.

## UPDATE 2026-11-27 (late): NEW BEST 0.095197475 with v4, rank 108

- `axhpAiDq` = `submissions/v4/sub_w2v_bert_v4_lm_beam64.csv` (v4 step 6000, 3-gram LM, α=0.5, β=1.0, beam 64): **0.095197475**, rank **108**, 8 of 100 submissions used.
- Previous best 0.106781862 (v2, `4EXkYMgD`): 10.9% less error, in line with validation (mean score 0.1826 -> 0.1646).
- Not selected as a final yet (selected at the time: `4EXkYMgD`, `AsUjEd4g`). Recommended: select `axhpAiDq` and `4EXkYMgD`.
- Next: re-tune α/β/beam for v4; then compression and the frugality check (v4 is 2.4 GB, limit 1,000 MB).

## UPDATE 2026-11-27 (late): duplicate v2 upload; v4 still not submitted

- Submission `67dsKJHR` was the **old v2 file** `sub_w2v_bert_v2_lm_beam64.csv` (checked from the file name on the Zindi submissions page, user screenshot). Same score as `4EXkYMgD`: 0.106781862.
- **Zindi now shows a different scale:** `4EXkYMgD` was 3.128590 on 2026-11-25 and is 0.106781862 now (`AsUjEd4g` 3.32328 -> 0.112789182). The reason is not confirmed.
- The file to upload is `submissions/v4/sub_w2v_bert_v4_lm_beam64.csv`.
- Leaderboard page, 2026-11-27 late: our rank **129** (0.106781862, 7 submissions). Rank 1 Brainiac 0.06236432, rank 10 0.070922136, rank 50 0.082315397. The old targets (< 2.00) use the previous scale; the two old scores convert with different ratios (29.3 and 29.5), so it is not a plain rescaling.

## UPDATE 2026-11-27 20:00 +08: v4 trained on Colab (6,000/6,000 steps)

- Run: Colab T4, 3 sessions, about 5 min per 100 steps. Drive: `MyDrive/fongbe_v4_colab/`. Local logs: `colab/run_v4/`. Local model copy: `models/w2v_bert_v4_colab/best_model` (step 6000).
- Lower is better; same clips for both models; RTF not yet measured:

| Model | Reliable 300: score / sylWER | Held-out uncertain 150: score / sylWER | Mean score |
|---|---|---|---|
| v2 | 0.1393 / 0.1734 | 0.2259 / 0.2644 | 0.1826 |
| **v4** | **0.1284 / 0.1600** | **0.2009 / 0.2368** | **0.1646** |

- Full reliable validation: v4 score 0.1334 / sylWER 0.1635 (2,396 clips); v2 0.1423 / 0.1757 (2,390 clips of ≤ 15 s).
- (The older v2 "uncertain150 = 0.2464" figure used a different sample, drawn before all uncertain audio was local.)
- Submissions in `submissions/v4/`: greedy (from Colab, verifier passed). The LM beam-64 file was **skipped on Colab** (`LM_OK` false: kenlm did not install), so it was generated locally (finished 2026-11-27 22:13, 136 min on the RTX 4050, 9,407 rows, verifier passed): `submissions/v4/sub_w2v_bert_v4_lm_beam64.csv`.
- Nothing submitted to Zindi yet; ask the user first.

## UPDATE 2026-11-27: second local cleanup (about 14 GB freed)

- Deleted: `models/{smoke_test,mms_300m_baseline,w2v_bert_baseline}` (local only; recovery means retraining), `models/lm_tuning/kn{4,5}_noheldout.arpa` (rebuildable), and `kaggle_v3/out_v4cpu_s1/v4/{best_model,resume_state}` (logs and `status.json` kept; re-fetch with `kernels output` for a CPU session 2).
- `scripts/infer.py` still defaults `--model_dir` to the deleted `models/mms_300m_baseline`, so always pass `--model_dir`.
- The only local model left is `models/w2v_bert_v2_religious/best_model` (current best).

## UPDATE 2026-11-27: v4-cpu session 1 result

- Kernel `sohaibashah/fongbe-v4-cpu-train` v1: COMPLETE. Stopped on time budget at **step 268/700** (687 min, about 2.5 min/step), so 2 more sessions would be needed.
- Only one evaluation ran (step 175). Re-scored locally on identical clips with `N_UNC=100 kaggle_v3/tools/compare_ckpts.py` (matches the Kaggle log). Lower is better; sylWER is syllable WER with tones. RTF not measured.

| Model | Reliable 200: score / sylWER | Held-out uncertain 100: score / sylWER | Mean score |
|---|---|---|---|
| v2 | **0.1395 / 0.1719** | 0.2257 / 0.2639 | **0.1826** |
| v4-cpu step 175 | 0.1510 / 0.1852 | **0.2215 / 0.2603** | 0.1863 |

- v4-cpu at step 175 is behind v2 on the mean: worse on conversation, slightly better on photo descriptions. The step-268 weights (`resume_state`) are not evaluated.
- Output: `kaggle_v3/out_v4cpu_s1/v4/`. Session 2 is **not** pushed; waiting for the user's decision.

## UPDATE 2026-11-26 17:00 +08: v4-cpu running on Kaggle CPU (stopgap until a GPU is available)

- **Kernel:** `sohaibashah/fongbe-v4-cpu-train`, source `kaggle_v3/kernel_v4_cpu/`. Version 1 was pushed 2026-11-26 about 17:00 +08.
- **Recipe:** the v3-cpu one (bottom 20 of 24 layers frozen, lr 5e-5, warmup 50, batch 4 × accum 4) on the **v4 data**: filtered and weighted uncertain p1/p2/p3, plus the extra audio.
- **Plan:** 700 steps. Eval every 175 steps on 200 reliable clips plus 100 held-out uncertain clips over 15 s; the best checkpoint is picked on the mean of the two. Resume state is saved every 100 steps.
- **Expected:** about 2 sessions (v3-cpu ran about 1.7 min/step, about 350 steps per session).
- **No test inference on CPU.** When done, run `infer.py` locally on the RTX 4050 (`--device cuda --batch_size 1`, beam 64, α 0.5, β 1.0).
- **To continue after session 1:**
  - `kernels output` → publish `v4/{resume_state,best_model,status.json}` as the new dataset `sohaibashah/fongbe-v4cpu-resume`.
  - Add it to `kaggle_v3/kernel_v4_cpu/kernel-metadata.json` `dataset_sources`, then push again.
- **Caveat:** v3-cpu with the same recipe ended at step 655/800 (session 2 stopped on its time budget) with a reliable fast-val of 0.1460, vs v2's 0.1395. It was roughly neutral overall. The full GPU run (Kaggle `kernel_v4` or Colab) is still the main bet.

## UPDATE 2026-11-26 16:50 +08: v4 moved to Google Colab (Kaggle GPU quota exhausted)

- **Notebook:** `colab/fongbe_v4_colab.ipynb`, generated by `colab/build_notebook.py`. Edit the builder, not the notebook. It runs the same v4 training as `kaggle_v3/kernel_v4/kernel.py`.
- **Inputs:** it downloads the four private Kaggle datasets (code, v2 checkpoint, audio, audio-extra) into the VM using the Colab secret `KAGGLE_API_TOKEN` (a `KGAT_` token of `sohaibashah`; `~/.kaggle/kaggle.json` belongs to a different account). Current Drive copy: `Colab Notebooks/fongbe_v4_colab_v2.ipynb`.
- **Run folder:** `MyDrive/fongbe_v4_colab/`. The trainer writes to local disk (`/content/v4`). A background thread mirrors each new `resume_state` and `best_model` to Drive atomically (`.tmp` then swap), along with `train.log` and `status.json`.
- **Drive trash:** files deleted through the Drive mount go to trash and still count against quota. The notebook permanently deletes trashed items whose parent is the run folder, via the Drive API (`auth.authenticate_user`).
  - **Not verified on Colab yet.** If it fails, it prints "purge skipped" and the old copies stay in trash.
- **Drive space:** about 12 GB peak (resume_state 3.5 GB + best_model 2.3 GB, briefly doubled while a new copy replaces the old).
- **Batch size:** micro 8 × accum 2 on GPUs with 38 GB or more (A100), else 4 × 4. The effective batch is 16 either way.
- **Session length:** `SESSION_MIN` defaults to 11.5 h. Lower it on the free tier.
- **Resuming:** every session is *Run all*. It resumes from `MyDrive/fongbe_v4_colab/resume_state` on its own and writes submissions to `MyDrive/fongbe_v4_colab/submissions/` when training is done.
- **Trainer change** (`scripts/train_w2v_bert.py`; the `fongbe-v3-code` dataset was re-versioned with it):
  - `resume_state/` and `best_model/` are now saved atomically through `atomic_swap()`.
  - On resume, a half-finished swap is recovered from `<name>.old`.
  - The function-local `import shutil` lines were removed.
  - Smoke-tested on the local GPU: 3-step train with saves, then a resume from a separate directory. Both OK.
- **Still to measure:** the step time on Colab. Check `Step N | Elapsed` in `train.log` after the first session.

## UPDATE 2026-11-26: v4 GPU run prepared (full fine-tune, ~298 h, filtered data)

- **Trainer (`scripts/train_w2v_bert.py`):**
  - **Weighted inclusion:** a `weight` column in any training CSV is the per-epoch probability that a clip is used (tone_low = 0.5).
  - **Second fast-val set:** `--unc_val_csv Train_uncertain.csv --n_unc_val N` adds held-out photo-description clips over 15 s. The best checkpoint is selected on the mean of the reliable and uncertain scores.
  - Smoke-tested on the local GPU.
- **Kaggle assets:**
  - `sohaibashah/fongbe-v4-audio-extra`: `train_uncertain_extra.tar`, 32,886 FLAC clips `unc_031842`+, every one checked against its WAV.
  - `fongbe-v3-code`: new version with the new trainer, fixed `infer.py` and `Train_uncertain_filtered.csv`.
- **Kernel `kaggle_v3/kernel_v4/`**, id `sohaibashah/fongbe-v4-gpu-train`:
  - **Requires a GPU:** it exits if none is attached.
  - **Audio:** merges all audio sources per split through symlinks.
  - **Training:** full fine-tune from v2, lr 3e-5, warmup 300, **6,000 steps** at batch 16 (about 1 epoch of the weighted data), eval and save every 500 steps.
  - **Time budget:** stops about 100 min before the 12 h limit.
  - **Inference when done:** `--batch_size 1`, beam 64, α 0.5, β 1.0.
- **To push:** `.venv/bin/python -m kaggle kernels push -p kaggle_v3/kernel_v4 --accelerator NvidiaTeslaT4`.
  - **2026-11-26:** the push was refused with "Maximum weekly GPU quota of 30.00 hours reached". Everything else is uploaded and ready (`fongbe-v4-audio-extra` ready; code dataset versioned). Re-run the push once the weekly quota resets.
  - The local extra tar was deleted after upload.
- **To resume:** publish `/kaggle/working/v4/{resume_state,best_model,status.json}` as `sohaibashah/fongbe-v4-resume`, add it to `dataset_sources`, and push again.
- **Expected sessions:** T4 speed for this model is unmeasured. Check `Step N | Elapsed` in the first session's log and adjust `--max_steps` if 6,000 won't fit in the weekly quota.

## UPDATE 2026-11-26 01:30 +08: automatic quality filter for the uncertain data

- **Per-clip scores:** `scripts/score_uncertain.py` greedy-decoded all 59,518 uncertain clips of ≤ 15 s (p1, p2, p3), plus the 2,391 reliable held-out clips, with v2. v2 never trained on the uncertain data.
  - Output: per-clip `seg_ser` (toneless), `tser` and `cond_ter` in `models/data_filter/clip_scores.csv`.
- **Median disagreement:**

| Set | Toneless | Tone |
|---|---|---|
| reliable val | 0.080 | 0.056 |
| p1 | 0.136 | 0.138 |
| p2 | 0.105 | 0.136 |
| p3 | 0.133 | 0.174 |

  So uncertain transcripts mostly match the words, but **tones disagree about 2.5× more than on clean data**. The spot check shows many tone marks are simply missing in the transcripts.
- **The filter:** `scripts/filter_uncertain.py` sets its cuts from the reliable-val 95th percentiles.
  - **drop:** `seg_ser > 0.333`. 6,047 clips / 15.5 h. The spot check shows clear mismatches plus some hard-but-valid clips.
  - **tone_low:** `cond_ter > 0.179`, weight 0.5. 17,196 clips / 44.9 h.
  - **keep:** 36,275 clips / 97.2 h.
  - Output: `Train_uncertain_filtered.csv`, 53,471 rows / 142.1 h, with `tier`, `weight` and the v2 scores.
- **Not done yet:**
  - The trainer doesn't support per-sample weights. Options: sample tone_low clips at half rate, or compute a per-sample CTC loss from logits.
  - The new p2/p3 audio still has to go to Kaggle as an extra FLAC dataset.
  - Whether the filter helps can only be measured by training: compare filtered vs unfiltered on the held-out uncertain clips over 15 s.

## UPDATE 2026-11-25: local cleanup (18 GB freed)

- **Deleted local copies that are already on Kaggle:**
  - `kaggle_v3/staging/ds_audio` (13 GB tars, now `fongbe-v3-audio`; Kaggle auto-extracted them into `<split>/audio/<split>/*.flac`)
  - `kaggle_v3/staging/ds_resume` and the session 1 models in `kaggle_v3/out_s1` (5.5 GB, now `fongbe-v3-resume`)
  - `kaggle_v3/staging/ds_ckpt` (just links to the v2 model)
- **Kept:** `kaggle_v3/staging/ds_code`, used to version the code dataset; the session 1 logs and `status.json`; all of `audio/` (the local working copy for GPU inference and filtering; the new p2/p3 uncertain audio is not on Kaggle yet).
- **Next resume:** after `kernels output`, recreate `kaggle_v3/staging/ds_resume` from the new output and use `datasets version` (not `create`) for `sohaibashah/fongbe-v3-resume`.
- **Don't use `kaggle_v3/tools/push_resume.sh` as is.** Its `pgrep` wait loop matched its own launcher shell and hung. Push manually or fix the pattern.

## UPDATE 2026-11-25 22:30 +08: rest of the uncertain audio downloaded

- `kaggle_v3/tools/fetch_uncertain_rest.py` streamed GCS `audio_train_uncertain_006`–`010` into `audio/train_uncertain/`.
  - It added **32,886 WAVs** (`unc_031842`+). All are readable, 16 kHz.
  - There is no archive `011`, and 4,698 CSV rows (2,627 p1 + 2,071 p2) have no audio anywhere on GCS.
- **Uncertain set now on disk:** 64,727 files, **183.5 h** (157.5 h at ≤ 15 s): p1 31,841, p2 31,122, p3 1,764.
- **Full training pool:** reliable 100.6 h + religious 39.9 h + uncertain 157.5 h ≈ **298 h** (was 219 h).
- **For the GPU run:**
  - p2/p3 transcripts are "uncertain tonal quality". Filter them automatically, which the rules allow: decode with v2, drop or down-weight clips whose syllable WER against their transcript is above a threshold.
  - The Kaggle dataset `fongbe-v3-audio` does **not** contain the new files. Build an extra FLAC tarball of `unc_031842`+ (about 5 GB) as a separate dataset, so the 13 GB doesn't have to be re-uploaded.
  - Re-run `kaggle_v3/tools/to_flac.py` logic for those ids. Its staging FLAC dir was deleted to save space; the tars in `kaggle_v3/staging/ds_audio/` remain.

## UPDATE 2026-11-25 21:30 +08: stronger LM tried. No gain, LM lever is used up.

- **Tooling:** KenLM `lmplz` and `build_binary` are compiled at `/home/syed/tools/kenlm_src/kenlm-master/build/bin/`.
  - Run them with `LD_LIBRARY_PATH=/home/syed/miniconda3/envs/kenlmbuild/lib`; the conda env `kenlmbuild` provides cmake and Boost.
  - Grid runner: `models/lm_tuning/run_kn_grid.sh`.
- **Results:** clean (held-out-free) Kneser-Ney LMs, v2 model, best weighted syllable WER:

| LM | Weighted syllable WER |
|---|---|
| home-made 3-gram | 0.2059 (α 0.5, β 1.0, beam 64) |
| KN 3-gram | **0.2052** (α 0.5, β 2.0, beam 64) |
| KN 4-gram | 0.2057 |
| KN 5-gram | 0.2056 |

  These are within noise. Higher order doesn't help, because the only allowed text is the training transcripts and test sentences are new. **Not worth a submission.**
- **Rules (`conventions.md` §5):**
  - Any Fongbe Bible text other than `Train_religious.csv` is **forbidden**, even though test religious audio comes from held-out books (2CH, PRO, ZEP, HAG, 2KI, 1CH).
  - Other public data must be free, licensed for commercial use, declared, and counted in the system size.
- **Next levers are acoustic:**
  1. Full GPU fine-tune when the Kaggle GPU quota resets.
  2. **More acoustic data:** `Train_uncertain.csv` covers about 198 h (p1/p2/p3), but only about 79 h of p1 is downloaded. GCS archives `audio_train_uncertain_006`–`010` hold the rest. Automatic filtering and weighting are allowed.
  3. Fix the `infer.py` batch padding.

## UPDATE 2026-11-25 20:00 +08: NEW BEST 3.1286

- **New best:** `submissions/sub_w2v_bert_v2_lm_beam64.csv` was submitted as `4EXkYMgD` and scored **3.128590**, **rank 81** (previous best 3.32328, `AsUjEd4g`, sub 5). Leaderboard on 2026-11-25: #1 Brainiac 1.8753, #2 lokpatchu 1.9379, #3–8 at 2.11–2.17.
- **Final selection:** both are checked on Zindi.
- **Where the gain came from:** the −0.195 gain is far more than validation predicted for beam 64 alone. The `infer.py` fixes did most of the work: log-softmax input, plus batch size 1 so padded frames aren't decoded. **Always generate submissions with `--batch_size 1`**, or fix the padding trim first.
- **Next decoder levers:**
  1. A properly smoothed 4/5-gram KenLM.
  2. Beam 128.
  3. Re-check RTF at 1 thread with beam 64 for frugality.

## UPDATE 2026-11-25 18:00 +08: decoder re-tune (tone-aware)

- **New script:** `scripts/tune_decoder_tonal.py` caches log-probs once, then grid-searches α/β and beam width.
  - Primary metric: syllable WER with tones, weighted 0.35 reliable / 0.33 photo-description.
  - Eval sets: 400 reliable held-out-speaker clips and 300 unseen uncertain clips longer than 15 s.
  - Outputs: `models/lm_tuning/`.
- **The LM had seen the validation sentences:** 100% of every train/val transcript is in `data/processed/fongbe_corpus_normalized.txt`, which is the LM corpus.
  - So tuning on the full LM is optimistic: 0.2013, vs **0.2078** for the same setting with the clean LM `models/lm_tuning/fongbe_3gram_noheldout.arpa`.
  - Sentences almost never repeat across speakers (0.2%), so test sentences are unseen and **the clean-LM numbers are the honest ones**.
- **Results (v2 model, clean LM, weighted syllable WER):**

| Decoding | Weighted syllable WER |
|---|---|
| Greedy | 0.2282 |
| α=0.5, β=1.0, beam 10 (sub 4, 3.3325) | 0.2078 |
| α=0.3, β=0.5 (sub 5) | 0.2081, slightly worse, so don't prefer it |
| **α=0.5, β=1.0, beam 64** | **0.2059** |

  α/β are already optimal, and the only gain is beam width, about 1% relative. **The LM is the limiting factor:** `scripts/build_arpa.py` is a home-made 3-gram (min_count 2). A properly smoothed Kneser-Ney 4/5-gram (KenLM `lmplz`) is the next decoder lever.
- **`infer.py` fixes:**
  - It now feeds log-softmax to pyctcdecode (it was passing raw logits).
  - With `--batch_size > 1` it still decodes padded tail frames, so **use `--batch_size 1`** for submissions until that's fixed.
  - Checked end to end: `infer.py` gives 0.1306 on rel400 vs the tuner's 0.1310.
- **Candidate submission:** `submissions/sub_w2v_bert_v2_lm_beam64.csv` (v2 model, full LM, α=0.5, β=1.0, beam 64, batch size 1). Expected gain over 3.3325 is small, roughly 0.02–0.04 on the displayed scale. **Not submitted; ask the user first.**
- **Frugality:** beam 64 costs more CPU decoding time. Re-check RTF on 1 thread before using it for the final submission.

## UPDATE 2026-11-25 16:45 +08 (read first)

**Validation bug found and fixed.**
- **The bug:** `evaluate()` in `scripts/train_w2v_bert.py` passed **syllabified** predictions to `score.measure()`. `score.py` works on plain tone-marked text, and its normaliser strips digits, so every predicted tone was lost. All earlier "fast val" numbers were therefore inflated: v2 read about 0.495, and its true score is **0.1395**.
- **The fix:** `evaluate()` now scores the raw predictions, and also logs `syllable_WER`, the leaderboard's own metric: WER on `syllabify()` tokens with the tone digits kept.
- **Same bug elsewhere:** `scripts/tune_decoder.py`, `scripts/eval_val_greedy_vs_lm.py` and `scripts/compare_decoding.py` also pass syllabified text to `score.py`. That means **the KenLM α/β were tuned without seeing tones**. To fix them, write raw predictions for `score.py`, or compute syllable WER on syllabify(ref) vs syllabify(pred). Then re-tune α and β. This is cheap: local GPU, no retraining.
- **Not affected:** submissions. `infer.py` syllabifies the final output, which is correct.

**v3-cpu session 1 result** (step 302/800, scored with the fixed metric using `kaggle_v3/tools/compare_ckpts.py`):

| Model | Reliable fast-val (200 clips) | Held-out photo descriptions (150 uncertain clips over 15 s, never trained on) |
|---|---|---|
| v2 | **0.1395** (sylWER 0.172) | 0.2464 (sylWER 0.289) |
| v3-cpu step 302 | 0.1502 | **0.2417** |

- The run is a small loss on conversational speech and a small gain on photo descriptions. Weighted by the test-set mix, it's **roughly neutral or slightly negative**. Training only the top 4 layers on CPU isn't buying much.
- v2 already handles the photo-description domain reasonably (0.25), so "domain C was missing" wasn't the main bottleneck.
- **Session 2:** `kaggle_v3/tools/push_resume.sh` uploads `kaggle_v3/staging/ds_resume` (published as `sohaibashah/fongbe-v3-resume`) and pushes the kernel automatically. The kernel resumes at step 302 and logs the corrected metric.
- **Better levers to weigh against more CPU sessions:**
  1. Re-tune the LM decoder with the tone-aware metric.
  2. A full fine-tune on GPU once the Kaggle GPU quota resets (weekly).
  3. A larger or better-matched LM text corpus.
- **Host restarts kill background jobs** (they died at 08:01, and the scratchpad was wiped). After any restart, re-check `kaggle_v3/*.log`.

Read this first, then `CLAUDE.md` (rules) and `PLAN_PROGRESS.md` (history and leaderboard).
Project path: `/home/syed/PhD/Zindi_Competitions/Zindi_BENIN`. The old path `/home/syed/PhD/Zindi_BENIN` is a symlink to it.

## Where things stand

- **Best public score:** 3.3325 (rank 59), from `submissions/sub_w2v_bert_v2_religious_with_lm.csv` (w2v-BERT v2, KenLM α=0.5 β=1.0).
  `sub_w2v_bert_v2_tuned_lm.csv` (α=0.3 β=0.5) exists locally. Its score is not recorded anywhere; ask the user whether it was submitted.
- **Rank 1:** 1.946. Target is below 2.00.
- **Running now:** v3 training on **Kaggle CPU** (there's no GPU quota). Kernel `sohaibashah/fongbe-v3-w2vbert-train`, version 1, started 2026-11-24 19:49 +08.
  - At 02:42 +08 it was at step 180/800, about 2.2 min per step. Training loss 0.24–0.40, still noisy.
  - The first validation score is at step 200, around 03:30 +08.
  - The session stops itself around 07:00 +08 after roughly 330 steps and saves `resume_state/`.
  - **About 3 sessions are needed for 800 steps**, plus one more CPU session for test inference.

## v3-cpu run configuration

- **Start point:** warm start from v2 (Kaggle dataset `sohaibashah/fongbe-w2vbert-v2-ckpt`, the same weights as `models/w2v_bert_v2_religious/best_model`).
- **Data:** all 3 training domains (reliable, religious, uncertain/p1 photo descriptions), clips ≤ 15 s, about 92k utterances, 219 h.
- **What trains:** the bottom 20 of 24 encoder layers and the feature projection are frozen. The top 4 layers and the CTC head train (121.9M params).
- **Optimizer:** torch AdamW, lr 5e-5, warmup 50, cosine schedule over 800 steps, batch 4 × accum 4 = 16.
- **Validation:** fast val on 200 held-out reliable utterances every 200 steps (`best_model/` keeps the best score). Resume state is saved every 100 steps.
- **Code:**
  - `kaggle_v3/kernel/kernel.py` is the Kaggle runner. It auto-detects CPU or GPU; with a GPU it runs the full 3,000-step plan on T4 x2.
  - `scripts/train_w2v_bert.py` is the trainer. It now supports `--freeze_layers`, `--resume_dir`, `--time_budget_min`, `--save_every`, `--audio_ext`, DDP via torchrun, and `--skip_final_eval`.

## Kaggle assets (all private, account `sohaibashah`)

| Dataset | Contents |
|---|---|
| `sohaibashah/fongbe-v3-code` | `scripts/`, CSVs, `normalize.py`, `score.py`, `src/syllabify.py`, `models/lm/fongbe_3gram.arpa` |
| `sohaibashah/fongbe-v3-audio` | `train_reliable.tar`, `train_religious.tar`, `train_uncertain.tar`, `test.tar` (16 kHz FLAC, 13 GB) |
| `sohaibashah/fongbe-w2vbert-v2-ckpt` | v2 checkpoint (warm start) |

Local staging for these datasets is in `kaggle_v3/staging/` (28 GB, can be regenerated with `kaggle_v3/tools/to_flac.py`). **Delete it if disk space is tight.**

## Next steps

### 1. When session 1 finishes (status COMPLETE, around 07:00 +08)

```bash
cd /home/syed/PhD/Zindi_Competitions/Zindi_BENIN
.venv/bin/python -m kaggle kernels status sohaibashah/fongbe-v3-w2vbert-train
.venv/bin/python -m kaggle kernels output sohaibashah/fongbe-v3-w2vbert-train -p kaggle_v3/out_s1
cat kaggle_v3/out_s1/v3/status.json          # step reached, best_fast_val
grep -E "Validation|Best" kaggle_v3/out_s1/v3/train.log
```

Log the step and fast-val score in `PLAN_PROGRESS.md`. v2's fast val is the comparison point; the target is below 0.40.

### 2. Publish resume state and push session 2

```bash
mkdir -p kaggle_v3/staging/ds_resume
mv kaggle_v3/out_s1/v3/resume_state kaggle_v3/out_s1/v3/best_model kaggle_v3/out_s1/v3/status.json kaggle_v3/staging/ds_resume/
echo '{"title": "fongbe-v3-resume", "id": "sohaibashah/fongbe-v3-resume", "licenses": [{"name": "other"}]}' > kaggle_v3/staging/ds_resume/dataset-metadata.json
.venv/bin/python -m kaggle datasets create -p kaggle_v3/staging/ds_resume -r zip   # session 3+: use `datasets version ... -m "after session N"`
# wait until: .venv/bin/python -m kaggle datasets status sohaibashah/fongbe-v3-resume  -> ready
# add "sohaibashah/fongbe-v3-resume" to dataset_sources in kaggle_v3/kernel/kernel-metadata.json (first time only)
.venv/bin/python -m kaggle kernels push -p kaggle_v3/kernel
```

- `kernel.py` finds `resume_state/trainer_state.pt` anywhere under `/kaggle/input` and resumes from it automatically.
- After a push, check the kernel is running and confirm the log says `Resumed from ... at step N`. Live log: `.venv/bin/python -m kaggle kernels logs -f sohaibashah/fongbe-v3-w2vbert-train`.
- Check that the `-r zip` upload kept the `resume_state/` and `best_model/` folders (`datasets files sohaibashah/fongbe-v3-resume`). This worked for the code dataset.

### 3. After step 800 (`status.json` shows `"done": true`)

- On CPU the kernel skips test inference, so test inference still needs to be built.
  - `scripts/infer.py` forces `OMP_NUM_THREADS=1`, which is too slow for 9,407 test clips on Kaggle CPU. Allow 4 threads for submission generation (keep 1 thread for the frugality benchmark).
  - Then run inference in its own CPU session, or locally on the RTX 4050 with `--device cuda`.
- Produce greedy and KenLM outputs (α=0.3, β=0.5; also try α=0.5, β=1.0). `infer.py` already applies `syllabify()`.
- Verify the CSV format with `scripts/verify_submission.py`.
- **Ask the user before submitting to Zindi.**
- Then check frugality: ≤ 1000 MB disk, ≤ 2 GB RAM, RTF ≤ 1.0 on 1 CPU thread. The plan is `scripts/quant_onnx.py` plus `measure_frugality.py`.

## Gotchas

- **Kaggle CLI:** `.venv/bin/kaggle` is broken because its shebang points to the old `Zindigi_BENIN` path. Always use `.venv/bin/python -m kaggle`.
- **Kaggle account:** the `sohaibashah` account also runs unrelated `pmc-*` and `tierfall-*` kernels. Leave them alone.
- **Uncertain audio:** `audio/train_uncertain/unc_030600`–`unc_031841` were zero-byte files from a truncated download. They were re-fetched from GCS `audio_train_uncertain_005.tar` (`kaggle_v3/tools/refetch_empty.py`), so the local audio is complete now.
- **More GCS data:** there are more uncertain archives on GCS (`audio_train_uncertain_006`–`010`) that were never downloaded. `Train_uncertain.csv` has 69,425 rows, but only 31,841 files are local. This is a possible next data gain.
- **Masked-spec warning:** "MISSING wav2vec2_bert.masked_spec_embed" when loading the checkpoint is expected; that parameter is freshly initialized and frozen.
- **Git:** nothing from this work is committed (`kaggle_v3/`, `scripts/train_w2v_bert.py`, `PLAN_PROGRESS.md`, `HANDOFF.md` and many helper scripts are untracked). Commit only when the user asks.
