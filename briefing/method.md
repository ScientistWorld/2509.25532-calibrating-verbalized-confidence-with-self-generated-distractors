# Paper's Method (high level)

## Key Contribution

The paper starts from the observation that a model asked "is this answer correct?" agrees too readily with whatever answer it is shown, so its stated confidence is saturated near 1. It proposes a training-free estimator that corrects for this tendency using alternatives the model generates itself, filtered with a small off-the-shelf NLI model, and combines the corrected stated confidence with a consistency signal from the model's own generations. No labels, fine-tuning or post-hoc calibration are involved.

## Main Claims Checked Here

1. With a budget of about 10 extra generations per question, the method is better calibrated (ECE, Brier) and ranks correct answers above incorrect ones better (AUROC) than verbalized confidence, self-consistency, sequence probability and the paper's own normalization step alone (Table 1, Qwen3-8B).
2. Its confidences are not saturated: almost all pairs of questions get distinct confidences (Table 4).
3. The NLI-based filtering matters: without it calibration and ranking get worse (Table 5).
4. Brute force does not close the gap: self-consistency with 100 samples stays worse (Fig. 4).

The reference implementation is `method/dinco_shortform.py`; `scripts/method.sh` runs it.
