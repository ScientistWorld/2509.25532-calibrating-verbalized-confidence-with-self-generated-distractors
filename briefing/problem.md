# Problem Definition

## Research Question

Large language models can answer short factual questions while expressing confidence in those answers. The problem is to estimate whether an individual generated answer is correct using only the question, the model's generated text, and model-accessible uncertainty signals, then produce a scalar confidence score that is well calibrated against actual correctness.

## Why It Matters

Poor confidence estimates make generated answers hard to trust: overconfident wrong answers are especially costly, while underconfident correct answers reduce usefulness. A good solution should identify uncertainty on a per-answer basis without relying on ground-truth labels at inference time.

## Success Criteria

A successful system should assign higher confidence to correct answers than incorrect answers and should be calibrated: among examples assigned a confidence near `p`, roughly a fraction `p` should be correct. Evaluation is on short-form open-domain question answering, where generated answers are marked correct against accepted aliases and confidence quality is measured by calibration and ranking metrics.
