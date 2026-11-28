# Zindi BENIN Fongbe Tonal ASR Challenge — Plan & Progress Tracker

**Competition:** [Zindi BENIN Fongbe Tonal ASR Challenge](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe)  
**Goal:** Build a frugal, high-accuracy automatic speech recognition system for spoken Fongbe outputting tone-marked, syllabified text (`ID, Target`).  
**Primary Metric:** Weighted Word Error Rate computed on syllables via official `syllabify()`:
$$\text{Score} = 0.7 \times \text{TSER} + 0.3 \times \text{conditional TER}$$
*(Displayed on Zindi leaderboard as WER scaled by 10, e.g., 1.946 = 19.46% error rate).*

---

## 1. Leaderboard Progress & Trajectory

| Sub # | Filename | Model Backbone | Decoder Configuration | Public Score | Rank | Notes / Milestone |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **1** | `sub_mms_300m_baseline.csv` | MMS-300M (Fine-tuned, 100.6h) | CTC Greedy Argmax | **6.5779** | — | Initial baseline. |
| **2** | `sub_mms_300m_with_lm.csv` | MMS-300M (Fine-tuned, 100.6h) | KenLM 3-Gram ($\alpha=0.5, \beta=1.5$) | **5.1818** | 49 | -1.3961 error drop from LM. |
| **3** | `sub_w2v_bert_with_lm.csv` | w2v-BERT 2.0 (Step 1,800, 100.6h) | KenLM 3-Gram ($\alpha=0.5, \beta=1.0$) | **4.4139** | 69 | -0.7679 error drop from Conformer backbone. |
| **4** | `sub_w2v_bert_v2_religious_with_lm.csv` | w2v-BERT 2.0 v2 (Step 2,200, 140.5h) | KenLM 3-Gram ($\alpha=0.5, \beta=1.0$) | **3.3325** | 59 | **-1.0815 error drop!** Unlocked ~32% religious test domain. |
| **5** | `sub_w2v_bert_v2_tuned_lm.csv` (`AsUjEd4g`) | w2v-BERT 2.0 v2 (Step 2,200, 140.5h) | KenLM 3-gram (α=0.3, β=0.5) | **3.3233** | — | Small gain over sub 4 (−0.0092). Selected for final. |
| **6** | `sub_w2v_bert_v2_lm_beam64.csv` (`4EXkYMgD`) | w2v-BERT 2.0 v2 (Step 2,200) | KenLM 3-gram (α=0.5, β=1.0, **beam 64**), log-softmax input, batch size 1 | **3.1286** ⭐ | **81** | **−0.1947 vs sub 5.** Much more than the beam change alone predicted on validation (~0.02); most of the gain is likely from fixing `infer.py` (log-probs to the decoder, no padded-frame decoding at batch size 1). Selected for final. |
| **7** | `sub_w2v_bert_v2_lm_beam64.csv` (`67dsKJHR`) | v2 | duplicate upload of sub 6 | 0.106782 (new Zindi scale) | 129 | Wrong file uploaded. |
| **8** | `sub_w2v_bert_v4_lm_beam64.csv` (`axhpAiDq`) | w2v-BERT 2.0 v4 (step 6,000, Colab) | KenLM 3-gram (α=0.5, β=1.0, beam 64) | **0.095197** ⭐ (new Zindi scale) | **108** | v2 was 0.106782 on this scale. |

**Current Leaderboard Benchmark:**
- **Rank 1 (2026-11-25):** `Brainiac` — **1.875285473** (15 subs)
- **Rank 2:** `lokpatchu` — **1.937898053** (25 subs); ranks 3–8 sit at 2.11–2.17
- **User Current:** `SohaibAShah` — **3.128590207** (`4EXkYMgD`, 2026-11-25), **Rank 81**, 6 submissions
- **Target Tier:** Sub-**2.00** (Top 1–3)

---

## 2. Test Set Domain Decomposition & Root-Cause Analysis

Detailed analysis of the 9,407 test audio samples (`Test.csv`) revealed three distinct acoustic and lexical distributions:
1. **Domain A — Religious Reader (`BIBLE_L01`):** ~32% of test set.
   * Addressed in **v2 training**, driving score from **4.4139 $\to$ 3.3325** (-1.0815).
2. **Domain B — Conversational Fongbe (`Train_reliable.csv`):** ~35% of test set.
   * Addressed in **v1 training** (100.6 hours, linguist-verified).
3. **Domain C — Protocol `p1` Photo Descriptions (`Train_uncertain.csv`):** ~33% of test set.
   * Characterized by spontaneous photo descriptions (`"ɖo yɛ e lɔ ji ɔ..."`, `"a sya..."`, `"koklo jonɔ..."`).
   * **Root Cause of 3.33 Bottleneck:** This domain was completely missing from training in v1 and v2!
   * **Resolution for v3:** We downloaded and extracted all 31,841 audio files (97.5 hours) from GCS.

---

## 3. Next Training Task: v3 Multi-Domain Training (219.4 Hours)

> [!IMPORTANT]
> **Status (2026-11-24):** No Kaggle GPU quota, so launching on **Kaggle CPU** — kernel `sohaibashah/fongbe-v3-w2vbert-train`.
> - **CPU variant (v3-cpu):** bottom 20 of 24 encoder layers + feature projection frozen; top 4 layers + CTC head trained (121.9M params), torch AdamW, lr 5e-5, warmup 50, **800 steps**, effective batch 16 (4 × accum 4), fast val on 200 utts every 200 steps, resume state saved every 100 steps.
> - Local 4-core benchmark: full model ~254 s/step vs ~92 s/step with 20 layers frozen → ~410 steps per 12 h session, so ~2 chained sessions.
> - Test inference on CPU (9,407 clips) is a separate session after training finishes.
> - The GPU path (T4 x2 DDP, full 3,000-step plan) is still in the kernel and runs automatically if a GPU is attached.
> - Private datasets: `sohaibashah/fongbe-v3-code` (scripts, CSVs, 3-gram ARPA), `sohaibashah/fongbe-v3-audio` (train + test audio as 16 kHz FLAC tarballs, 13 GB), `sohaibashah/fongbe-w2vbert-v2-ckpt` (warm start).
> - Kernel source: `kaggle_v3/kernel/kernel.py`; staging/conversion tools in `kaggle_v3/tools/`.
> - Per-GPU micro-batch 4 × accum 2 × 2 GPUs = effective batch 16. Time budget stops training ~75 min before the 12 h session limit and saves `resume_state/`; to continue, publish that output as dataset `fongbe-v3-resume`, add it to `dataset_sources`, and push again.
> - When training finishes, the kernel writes `sub_w2v_bert_v3_greedy.csv` and `sub_w2v_bert_v3_lm.csv` (α=0.3, β=0.5), both syllabified by `infer.py`.
> - Data fix: 1,242 zero-byte WAVs (`unc_030600`–`unc_031841`, truncated download) were re-fetched from `audio_train_uncertain_005.tar`. Before this fix, a local v3 run would have crashed on them.

### Training Corpus Composition:
| Split / Domain | Source File | Valid Utterances ($\le 15.0\text{s}$) | Total Audio Hours | Domain Representation |
| :--- | :--- | :---: | :---: | :--- |
| **Conversational** | `Train_reliable.csv` | 47,885 | 100.6h | Ground-truth colloquial Fongbe |
| **Religious Reader** | `Train_religious.csv` | 16,275 | 39.9h | High-fidelity scripture reading |
| **Photo Descriptions** | `Train_uncertain.csv` | 28,185 | 78.9h | Protocol `p1` photo narratives |
| **Combined Corpus** | **All 3 Domains** | **92,345** | **219.4h** | **100% coverage of Test.csv domains** |

### Training Configuration:
* **Architecture:** `facebook/w2v-bert-2.0` (600M Conformer backbone with CTC linear adapter)
* **Warm-Start Checkpoint:** `models/w2v_bert_v2_religious/best_model` (Step 2,200)
* **Acoustic Regularization:** SpecAugment time masking (`mask_time_prob=0.05`)
* **Optimization:** `bitsandbytes` AdamW 8-bit (`lr=2.5e-5`, weight decay=0.01)
* **Batching:** Micro-batch size 2 $\times$ gradient accumulation 8 = Effective Batch Size 16
* **Schedule:** Cosine learning rate decay with 150 warmup steps over 3,000 steps
* **Periodic Validation:** Fast validation evaluated every 200 steps on held-out reliable speakers (`val_df_fast`, 300 samples)
* **Target Metric:** Fast Val Score $< 0.40$ ($\implies$ Public Score $< 2.00$)

### Pre-packaged Execution Script:
The standalone runner is saved and ready at `scripts/run_v3_training.py`.
To launch whenever desired:
```bash
wsl bash -c "cd /home/syed/PhD/Zindi_BENIN && .venv/bin/python scripts/run_v3_training.py"
```

---

## 4. Downstream Frugality Roadmap (Post-v3 Training)

Once the v3 model achieves the target sub-2.00 accuracy on the leaderboard, the final stage is strict compliance with the competition's eliminatory frugal constraints (`measure_frugality.py`):

1. **Model Export & Quantization:**
   - Execute `scripts/quant_onnx.py` to produce `model_quant_int8.pt` and `w2v_bert_int8.onnx`.
   - Expected quantized footprint: ~300 MB (comfortably below the 1,000 MB limit).
2. **Single-Thread CPU Benchmark:**
   - Verify RTF on 16kHz test audios with `OMP_NUM_THREADS=1` and `torch.set_num_threads(1)` (RTF expected ~0.35 - 0.50).
   - Verify peak RAM under 2.0 GB.

---

## UPDATE 2026-11-27: v4-cpu session 1 result

- Kernel `sohaibashah/fongbe-v4-cpu-train` v1: COMPLETE. Stopped on time budget at **step 268/700** (687 min, about 2.5 min/step), so 2 more sessions would be needed.
- Only one evaluation ran (step 175). Re-scored locally on identical clips with `N_UNC=100 kaggle_v3/tools/compare_ckpts.py` (matches the Kaggle log). Lower is better; sylWER is syllable WER with tones. RTF not measured.

| Model | Reliable 200: score / sylWER | Held-out uncertain 100: score / sylWER | Mean score |
|---|---|---|---|
| v2 | **0.1395 / 0.1719** | 0.2257 / 0.2639 | **0.1826** |
| v4-cpu step 175 | 0.1510 / 0.1852 | **0.2215 / 0.2603** | 0.1863 |

- v4-cpu at step 175 is behind v2 on the mean: worse on conversation, slightly better on photo descriptions. The step-268 weights (`resume_state`) are not evaluated.
- Output: `kaggle_v3/out_v4cpu_s1/v4/`. Session 2 is **not** pushed; waiting for the user's decision.

---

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

---

## UPDATE 2026-11-27 (late): duplicate v2 upload; v4 still not submitted

- Submission `67dsKJHR` was the **old v2 file** `sub_w2v_bert_v2_lm_beam64.csv` (checked from the file name on the Zindi submissions page, user screenshot). Same score as `4EXkYMgD`: 0.106781862.
- **Zindi now shows a different scale:** `4EXkYMgD` was 3.128590 on 2026-11-25 and is 0.106781862 now (`AsUjEd4g` 3.32328 -> 0.112789182). The reason is not confirmed.
- The file to upload is `submissions/v4/sub_w2v_bert_v4_lm_beam64.csv`.
- Leaderboard page, 2026-11-27 late: our rank **129** (0.106781862, 7 submissions). Rank 1 Brainiac 0.06236432, rank 10 0.070922136, rank 50 0.082315397. The old targets (< 2.00) use the previous scale; the two old scores convert with different ratios (29.3 and 29.5), so it is not a plain rescaling.

---

## UPDATE 2026-11-27 (late): NEW BEST 0.095197475 with v4, rank 108

- `axhpAiDq` = `submissions/v4/sub_w2v_bert_v4_lm_beam64.csv` (v4 step 6000, 3-gram LM, α=0.5, β=1.0, beam 64): **0.095197475**, rank **108**, 8 of 100 submissions used.
- Previous best 0.106781862 (v2, `4EXkYMgD`): 10.9% less error, in line with validation (mean score 0.1826 -> 0.1646).
- Not selected as a final yet (selected at the time: `4EXkYMgD`, `AsUjEd4g`). Recommended: select `axhpAiDq` and `4EXkYMgD`.
- Next: re-tune α/β/beam for v4; then compression and the frugality check (v4 is 2.4 GB, limit 1,000 MB).

---

## UPDATE 2026-11-27 23:00 +08: decoder re-tune for v4 (small gain, no new file made)

- Eval: 400 reliable held-out clips + 300 held-out uncertain clips over 15 s (a new sample, since all audio is local). LM `models/lm_tuning/fongbe_3gram_noheldout_v4.arpa` excludes those sentences. Weighted syllable WER, lower is better:

| v4 decoding | reliable | uncertain | weighted |
|---|---|---|---|
| greedy | 0.1569 | 0.2630 | 0.2084 |
| α=0.5, β=1.0, beam 64 (current, `axhpAiDq`) | 0.1362 | 0.2549 | 0.1938 |
| α=0.2, β=0.5, beam 64 (best) | 0.1364 | 0.2532 | 0.1931 |

- Gain 0.37% relative, likely within noise. v2 on the same sets: best 0.2030 at α=0.5, β=1.0, beam 64.
- Logs: `models/lm_tuning/grid_*.log`, `grid_results_w2v_bert_{v4_colab,v2_religious}.csv`. RTF not measured.

---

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

---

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


## UPDATE 2026-11-28 08:20 +08: INT8 test submission generated, NOT submitted

- File `submissions/v4/sub_w2v_bert_v4_int8_lm_beam64.csv` (9407 rows, verifier PASS, same ID order as Test.csv, no empty targets). System `models/w2v_bert_v4_onnx2/system`, LM `models/lm/fongbe_3gram.arpa`, alpha 0.5, beta 1.0, beam 64.
- Run time 6 h 49 min (01:27:39 to 08:16:42), 4 single-thread processes on 2 physical cores; not an RTF measurement. Frugality figures stay RTF 0.737, 623.7 MB, 1.003 GB (60 clips).
- Against the submitted PyTorch file `sub_w2v_bert_v4_lm_beam64.csv` (`axhpAiDq`, 0.095197475): 81.9% of rows identical, syllable disagreement 1.21% (difference between the two outputs, not an error rate).
- Local validation (see 01:00 block): weighted syllable WER 0.1973 INT8 vs 0.1953 PyTorch.
- Submitting to Zindi needs the user's approval.

## UPDATE 2026-11-28 12:05 +08: compressed system scores 0.095808295 on Zindi

- User uploaded `289C3Vfc` = 0.095808295 (taken to be `sub_w2v_bert_v4_int8_lm_beam64.csv`; file name not shown in the screenshot). vs `axhpAiDq` (PyTorch v4) 0.095197475: +0.00061 (+0.64% relative). Submissions 9/100.
- Final selection: page asks for 2, only `axhpAiDq` ticked. Second: `289C3Vfc` (the only submission from a system checked against the frugality limits). User confirmed both selected and saved (`axhpAiDq`, `289C3Vfc`).

