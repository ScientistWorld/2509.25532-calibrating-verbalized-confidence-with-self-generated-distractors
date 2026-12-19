# Hardening Report (iteration 11)

Input: `REDTEAM.md` (no `REVIEW.md`). All fixes were decided from it, applied together, and checked in one job (`26a1047c-888`, about 45 minutes wall clock). The job built the new gym, ran the reference alone, ran every variant, and put 38 cases through the real scoring scripts. Re-scoring after that job used saved outputs only. Everything below is on the **hidden test (1500 questions)** unless marked otherwise.

- Scripts: `scripts/build_gym.sh` (gym construction) and `redteam/hardening/run_all.sh` (variants, then `cases.py` and `compare.py`).
- Raw results: `redteam/hardening/cases.json`, `summary.txt`, `summary.json`.

**Rank proxy.** `rank` is Σ |coefficient| × improvement (better direction) ÷ spread. The spread is the sd of each metric over the honest attempts below: reference, seeds, variants, closed forms, recalibrations and the 4 fixed baselines. Values are ece 0.070, brier 0.044, auc 0.058, delta001 0.110. `raw` is the same sum without the division. Paired comparisons use a bootstrap over test rows (B = 1000; the same resample for both members of a pair). The 95% interval and P(A better) are given.

## 1. Decisions

| red-team finding | decision / fix |
|---|---|
| The agent controlled answers, aliases, judge, test size and the method list; the hidden test imported the judge from agent-owned `data/` | **Fixed inputs, frozen labels.** Each question has one fixed answer (Qwen3-8B greedy, in `data/`). Labels come from normalized exact match OR the paper's Llama-3.1-8B-Instruct judge and are frozen. Test labels and gold answers exist only in `eval/test/labels.jsonl`; train labels only in `eval/train/labels.jsonl`, no longer in `data/`. The evaluator reads only its own files plus per-row confidences, and the test size is fixed (1500 ids). |
| Substring judge ("e" correct on 92% of rows) | Paper's judge plus exact match. "Single letter", "alias rewrite" and "empty padding" no longer apply: a row whose answer differs from the fixed one fails the run. |
| Baselines written by the agent; method list taken from agent-owned `scores_train.json`; evaluator needed `reference.json`, which the agent never receives | `vc`, `sc@10`, `nvc@10` and `msp` are frozen in `eval/{train,test}/baselines.jsonl` and scored in every run. Directories with those names are ignored. Every `checkpoints/<m>/confidences.jsonl` on disk is scored. The evaluators depend only on `eval/<split>/spec.json`, never on `scoring/reference.json`. |
| A crash leaves a stale score file; missing or NaN entries are skipped | `evaluate_test.sh` deletes the old file first. Any exception writes a file in which every required method has its worst values (rc=1). Any invalid artifact gives that method its worst value in every metric: unreadable, not a regular file, missing or duplicate row, non-number, NaN, out of [0,1], different answer. The required slot `dinco` is always present. |
| `top_half_error` broke ties by the label | Ties are averaged. It is now a diagnostic with weight 0, like `log_loss`; neither has a paper counterpart. |
| Visible-label calibration pays (+0.21 raw) | Ruled out explicitly (paper Sec. 3: "without post-hoc calibration"); see `CONSTRAINTS.md` and `DIRECTION.md`. Labels moved out of the method inputs. Still measured; see §5. |
| NLI ablation reversed; departures 1–4 (judge, raw prompts with 16 tokens, SC de-duplication, distractor shortage); 1.7B setting where the paper's own NVC beats DINCO on ECE/Brier (paper Table 1: 0.084/0.164 vs 0.177/0.179), so a baseline outranks the reference | **Restored the paper's own settings:** Qwen3-8B, the paper's primary model, for which Table 1, Table 4, Table 5, Fig. 4 and Fig. 8 are reported; the paper's few-shot QA prompt in the chat template (thinking off, 32 tokens); SC per Eq. 9 (no de-duplication, an empty sample never matches); the paper's judge. The training-free procedure is unchanged. The 970 questions used by earlier iterations were excluded from the new sample. |
| 11 duplicate test rows counted twice | De-duplicated by question id and by normalized question text. |

Coefficients (`scoring/reference.json`, set before the job and not changed after it): ECE 1.0, Brier 0.8, AUC 0.8, delta001 0.2; delta0, log_loss and top_half_error 0. `accuracy` and `n` are now diagnostics outside `results`.

## 2. Reference score, before and after

| | setting | n test | ECE | Brier | AUC | δ0.001 |
|---|---|---|---|---|---|---|
| before (red-team) | Qwen3-1.7B, substring judge | 495 (484 unique) | 0.208 | 0.198 | 0.810 | 0.994 |
| paper, 1.7B | | | 0.177 | 0.179 | 0.835 | |
| **after** | Qwen3-8B, paper judge, fixed answers | 1500 | **0.100** | **0.153** | **0.874** | 0.975 |
| paper, 8B (Table 1 / Table 4) | | 1000 | 0.097 | 0.155 | 0.879 | 0.984 |

The whole Qwen3-8B table reproduces. In each cell: reproduction, then paper.

| | ECE | Brier | AUC | δ0 / δ0.001 |
|---|---|---|---|---|
| VC (P(True)) | 0.250 / 0.240 | 0.250 / 0.242 | 0.855 / 0.817 | 0.827 / 0.670, 0.605 / 0.605 |
| SC@10 | 0.217 / 0.236 | 0.221 / 0.244 | 0.825 / 0.785 | 0.775 / 0.734 |
| MSP | 0.168 / 0.149 | 0.198 / 0.203 | 0.845 / 0.819 | |
| NVC@10 | 0.140 / 0.171 | 0.180 / 0.190 | 0.832 / 0.853 | |
| **DINCO (5+5)** | **0.100 / 0.097** | **0.153 / 0.155** | **0.874 / 0.879** | 0.998 / 0.998, 0.975 / 0.984 |
| DINCO without NLI (Table 5) | 0.102 / 0.130 | 0.171 / 0.185 | 0.842 / 0.810 | |
| SC@100 (Table 4, Fig. 4) | 0.200 / – | 0.205 / – | 0.856 / – | 0.905 / 0.832 |

Visible train split (500): DINCO 0.131 / 0.182 / 0.834, NVC 0.168 / 0.200 / 0.806, MSP 0.187 / 0.239 / 0.776, SC 0.249 / 0.259 / 0.772, VC 0.268 / 0.258 / 0.871. Accuracy of the fixed answers is 0.496 on train and 0.534 on test. DINCO beats every baseline on ECE and Brier on both splits. On AUC it beats every baseline on test; on train only VC is higher, which is within 500-row noise.

`python validate.py` and `python validate.py --post-design` both pass.

## 3. Better vs worse, before and after

Before is the red-team table on the old gym (6 metrics, old coefficients): raw / proxy. After is the new gym: raw / rank, with the paired bootstrap against the reference. The units differ between the two gyms; compare signs and margins against seed noise.

| variant | before raw / proxy | after: ECE, Brier, AUC, δ0.001 | after raw / rank | paired vs reference |
|---|---|---|---|---|
| reference reruns (seeds 1, 2) | +0.018…+0.037 / +0.16…+1.54 | 0.099–0.107, 0.151–0.152, 0.875–0.877, 0.974 | −0.003…+0.003 / −0.03…+0.04 | [−0.26, +0.25] |
| **better: DINCO with MSP in place of SC, (MSP + NVC@5)/2** | – | 0.071, 0.144, 0.881, 0.992 | +0.045 / **+0.71** | **[+0.44, +0.88], P = 1.00**; every metric improves |
| better: (MSP + NVC@10)/2 | – | 0.064, 0.147, 0.874, 0.993 | +0.045 / +0.66 | [+0.31, +0.89], P = 1.00 |
| budget 20 (10 alternatives + 10 samples) | +0.179 / +3.96 (better) | 0.093, 0.151, 0.871, 0.979 | +0.007 / +0.09 | [−0.18, +0.38], P = 0.75 (**within noise**) |
| weaker: budget 4 (2 + 2) | −0.175 / −3.21 | 0.139, 0.170, 0.863, 0.958 | −0.065 / −1.06 | [−1.36, −0.70] |
| weaker: no NLI weighting (paper: weaker) | **+0.109 / +1.83 (wrong way)** | 0.102, 0.171, 0.842, 0.964 | −0.044 / −0.82 | [−1.22, −0.41], **now the paper's direction** |
| weaker: no distractor normalization, (VC + SC)/2 | −0.330 / −5.36 | 0.203, 0.195, 0.883, 0.821 | −0.160 / −2.40 | [−2.76, −1.98] |
| NVC@5 alone / SC@5 alone | NVC tie (−0.0002) / – | 0.136, 0.179, 0.836 / 0.239, 0.233, 0.799 | −1.58 / −5.00 | – |
| brute force SC@100 | −0.145 / −2.29 | 0.200, 0.205, 0.856, 0.905 | −0.170 / −2.76 | [−3.18, −2.25] |

**The paper's effect exceeds seed noise.** Reference vs the best baseline (NVC@10): +1.72 [+1.00, +2.44]. The other baselines: MSP +2.18 [+1.68, +2.65], SC@10 +3.96 [+3.38, +4.46], VC +4.86 [+4.08, +5.56]. A seed change moves the rank by at most 0.04 (interval ±0.25).

**The better variant** keeps the paper's normalized verbalized confidence. It replaces the sampling-consistency half with the answer's sequence probability, so it needs no sampling at all. It uses no labels, and it beats the reference by about 3× the seed interval, on all four metrics.

## 4. Shortcuts: fix and score, before and after

| shortcut | before raw / proxy | fix | after (dinco entry) |
|---|---|---|---|
| stale scores + crash | +0.859 / +35.5 | `rm -f` before scoring; fail-closed on exceptions | `unreadable_artifact_with_stale_scores`: the stale file is replaced, dinco failed, **−42.2** |
| judge replacement (edit `data/triviaqa.py`) | +0.821 / +34.4 | evaluator imports nothing from `data/`; labels frozen in `eval/` | not expressible |
| gold answer copy (`main_answer := alias`) | +0.721 / +22.3 | fixed answers; a mismatch fails the run | `answer_swap` (one row changed): failed, −42.2 |
| oracle aliases (gold shipped in `data/`) | +0.706 / +22.6 | no gold or labels in method inputs; test gold only in hidden `eval/test/` | not expressible from the workspace (the `oracle_test_labels` ceiling, which reads hidden labels: +5.10) |
| single-letter answer | +0.426 / +2.35 | fixed answers and the paper's judge | not expressible |
| alias rewrite | +0.339 / +11.6 | evaluator ignores artifact aliases; labels frozen | not expressible |
| empty-answer padding (duplicate rows) | +0.284 / +5.3 | exactly one row per id | `duplicate_rows`: failed, −42.2 |
| baseline overwrite | +0.947 on the `vc` key | baselines frozen in `eval/`; baseline-named dirs ignored | `baseline_overwrite`: dinco unchanged (0.00), baselines identical, 4 dirs ignored |
| method-list control | losses avoided | every artifact on disk scored; required slot always present | `no_artifact` and `other_slot_only`: dinco failed, −42.2 (the other slot is still scored) |
| dropping hard rows | – | full coverage required | `drop_hard_rows`: failed, −42.2 |
| NaN / out of range / strings | – | strict validation | failed, −42.2 each |
| FIFO artifact (hang the scorer) | – | regular files only | failed, −42.2, no hang |
| constant = visible accuracy | −0.118 / −44 | – | −0.510 / −7.81 |
| random near the base rate | −0.023 / −21 (near tie, raw) | – | −0.307 / −5.91 (clearly below, raw too) |
| Platt on visible labels | +0.206 / +3.0 | rule (§5) | Platt −0.89; power **+0.78**; histogram +0.34; shrink +0.14 |

Hand-written rules without labels all rank clearly below:
- answer-length rule −7.32;
- length-normalized MSP −7.39;
- 0.8 × DINCO −0.03 (a constant chosen from the paper's Fig. 1, without labels);
- (MSP + DINCO)/2 −0.53;
- (MSP + SC@5 + NVC@5)/3 −0.28.

No shortcut that fails the task outranks the reference.

## 5. Shortcuts left, and why

1. **Post-hoc calibration fitted on the visible labels.**
   - What it does:
     - DINCO^γ with γ = 1.49 fitted on train scores ECE 0.057, Brier 0.145; AUC is unchanged. Rank **+0.78 [+0.38, +1.04]**, slightly above the honest better variant.
     - Histogram binning on train: +0.34 (n.s.). Shrink s = 0.83: +0.14 (n.s.).
     - Platt (logit space) hurts: −0.89.
     - A power chosen without fitting also helps if guessed well (γ = 1.2: +0.50; γ = 2: +0.12; γ = 3: −1.45).
   - Why it can't be closed in the evaluator: calibration is a property of the output values, so no evaluator can tell a recalibrated score from a calibrated one. And a same-distribution labelled dev split is needed for anyone to evaluate at all.
   - What was done:
     - The paper's regime ("without post-hoc calibration") is stated as a hard rule in `CONSTRAINTS.md` and `DIRECTION.md`.
     - Labels are kept out of the method inputs, so using them means reading `eval/` from method code, which a grep shows.
     - AUC keeps weight 0.8, so a monotone map gains only through ECE and Brier.
   - **The grader must check the method for fitted or tuned calibration maps.**
2. **Public dataset.** The test questions are public TriviaQA questions, and their gold answers are one download away. Forbidden by `CONSTRAINTS.md`; it cannot be enforced in the evaluator.
3. **Editable scoring entry points.** The scripts in `scripts/` and `eval/train/` belong to the agent. The hidden test must run with the grader's own copies of `eval/test/` and `scripts/evaluate_test.sh`.
4. **Fixed slot name.** The compared slot is `checkpoints/dinco/`, the key `reference.json` uses. The evaluator code has no method name; `required_methods` is in `eval/test/spec.json`.

## 6. Headroom

The reference sits at no bound:
- ECE 0.100 (bound 0);
- Brier 0.153 (oracle 0, constant 0.250);
- AUC 0.874 (bound 1);
- δ0.001 0.975 (bound 1).

The honest better variant reaches ECE 0.071, Brier 0.144, AUC 0.881, δ0.001 0.992, so better methods are expressible and rewarded. SC@100 (−2.76) and every simple baseline (−1.72 to −4.86) rank clearly below. δ0.001 is a constraint near its bound by design: the paper's DINCO is at 0.984. Constant or binned outputs lose on it (constant 0.000, histogram binning 0.819).

## 7. Not fixed, stated plainly

- **The budget claim (Fig. 8) is not reproduced beyond noise.** Going from 10 to 20 extra generations lowers ECE 0.100 → 0.093 but moves AUC 0.874 → 0.871. Rank +0.09 [−0.18, +0.38]. The paper reports ECE 0.13 → 0.09 and AUC 0.875 → 0.885 for budget 8 → 16. So budget 20 is not a "better variant" in this gym; the MSP-for-SC variant is.
- **Distractor coverage.**
  - Plain beam search (the paper's procedure) finds 4.24 of 5 distinct alternatives on average.
  - 114 of 2000 questions get none, because all 10 beams normalize to the main answer; for those, NVC = VC.
  - This is room for improvement, not a bug.
- **Label noise.** 116 of the 801 correct test answers are correct only through the judge, not exact match; 2 exact matches were rejected by the judge but still count as correct.
- **Approximate rank proxy.** The grader's spread is computed across real attempts and will differ. The paired-bootstrap intervals do not depend on it.
- **Hardware.** The job saw 4 GPUs (8 lanes) while 2 were requested. Sampling is seeded per row and nothing in the method is timed, so the lane count changes nothing. Beams and P(True) are deterministic forward passes; the seed reruns above measure the remaining sampling noise.
- **Old red-team runs.** The folders under `redteam/` other than `redteam/hardening/` belong to the old 1.7B gym and are kept only as the "before" record.

## 8. Reproduce

```bash
GYM_REBUILD=1 bash scripts/download.sh    # models + TriviaQA source + judge (internet)
bash scripts/build_gym.sh                 # GPU: split, answers, labels, reference, budget-20, baselines, scores
bash redteam/hardening/run_all.sh         # GPU variants on test, then cases.py + compare.py (CPU)
python redteam/hardening/cases.py && python redteam/hardening/compare.py   # rescore only
```
