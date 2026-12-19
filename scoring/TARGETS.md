# Evaluation Targets

## Primary: triviaqa_qwen3_8b_shortform

Per-answer confidence for Qwen3-8B's fixed greedy answers to TriviaQA questions (500 visible / 1500 held-out), paper Table 1 (Qwen3-8B), Table 4 and Table 5 setting.

- **Primary metric:** `ece` (lower is better, rank weight 1.0)
- **Benefit metrics:** `brier` (lower, 0.8), `auc` (higher, 0.8)
- **Constraint metric:** `delta001` (higher, 0.2): share of question pairs whose confidences differ by more than 0.001; guards against saturated or collapsed confidences
- **Diagnostics (weight 0):** `delta0`, `log_loss`, `top_half_error`
- **Baselines (fixed by the gym, scored in every run):** `vc`, `sc` (10 samples), `nvc` (10 alternatives), `msp`
- **Reference to beat (`dinco`, held-out test):** ECE 0.100, Brier 0.153, AUROC 0.874, delta001 0.975
- **How to run:** `scripts/method.sh` writes `checkpoints/dinco/confidences.jsonl` (GPU); `scripts/evaluate_train.sh` and `scripts/evaluate.sh` score the visible split; `scripts/evaluate_test.sh` scores the held-out split where `eval/test/` is present.
