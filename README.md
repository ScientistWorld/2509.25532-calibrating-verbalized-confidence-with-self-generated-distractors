# Calibrating Verbalized Confidence with Self-Generated Distractors

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.25532"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.25532-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.25532](https://arxiv.org/abs/2509.25532) |
|:---|:---|
| **Domain** | Language model calibration / question answering |
| **TL;DR** | DINCO calibrates a language model's stated confidence by normalizing it against confidence assigned to self-generated alternative answers. |

## Summary

The paper studies confidence estimation for generated answers, focusing on cases where a language model can verbalize whether its own answer is correct but tends to be overconfident. DINCO generates distractor answers for the same question, scores their verbalized confidence, filters them with semantic entailment and contradiction checks, and normalizes the main answer's confidence by the resulting competing confidence mass. It then averages this normalized confidence with a self-consistency estimate. The reported experiments show improved calibration error, Brier score, and AUROC on short-form QA and long-form factuality settings.

## Problem

Large language models can answer short factual questions while expressing confidence in those answers. The problem is to estimate whether an individual generated answer is correct using only the question, the model's generated text, and model-accessible uncertainty signals, then produce a scalar confidence score that is well calibrated against actual correctness.

## The paper's method

The paper proposes DINCO, a confidence estimator that calibrates a model's verbalized confidence by comparing the chosen answer against self-generated distractor answers and by combining the result with self-consistency.

## Key results of the paper

- On TriviaQA with Qwen3-1.7B, the paper reports substantially lower ECE for DINCO than raw verbalized confidence.
- The NLI-weighted ablation is a secondary claim in the paper; this workspace documents it as not reproduced in the current Qwen3-1.7B run.

## Run it

```bash
pip install sciworld
sw research 2509.25532 --mode innovate --agent claude-code
sw evaluate 2509.25532
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

