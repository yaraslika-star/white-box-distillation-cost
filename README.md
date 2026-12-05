# Is White-Box Distillation Worth It?

Code, notebooks and results for the COE549 (Advanced Large Language Models, Lebanese American University) final paper by Yara Slika:
*Is White-Box Distillation Worth It? Quality and Cost of Distilling a 1.5B Teacher into GPT-2 124M.*

We distill MiniLLM's GPT-2 1.5B teacher into GPT-2 124M on Dolly and compare six students under one budget on a single
Kaggle Tesla T4 (16 GB), measuring quality (ROUGE-L, greedy and sampled, on DollyEval and Self-Instruct), confidence (entropy)
and cost (training time, teacher time, peak GPU memory).

| Student | Training signal |
|---|---|
| SFT | cross-entropy on the human answers (baseline) |
| SeqKD | cross-entropy on answers the teacher generated once (black-box) |
| FKL / RKL | 0.5 CE + 0.5 forward / reverse KL to the live teacher (white-box) |
| FKL-top20 / RKL-top20 | the same, from the teacher's top-20 probabilities stored once (100.5 MB), without the teacher in training |

## Repository layout

```
code/
  kd_project_v1.py          runs A, B, C (SFT, SeqKD, live FKL/RKL, live top-20 check)
  kd_project_v2.py          runs D, E, S2, S3, L1, L2, L3 (store, no-CE ablation, seeds, 20 epochs)
notebooks/
  kd_distillation_part1_kaggle.ipynb   Kaggle runner for v1 (RUN = SMOKE, A, B, C)
  kd_distillation_part2_kaggle.ipynb   Kaggle runner for v2 (PRESET = SMOKE2, D, E, S2, S3, L1, L2, L3)
data/
  seqkd_teacher_answers.jsonl          the teacher's 11,435 generated answers (run A, 112.6 min), reused by later runs
results/run_<X>/
  results_<X>.json                     all metrics, costs and per-epoch history of run X
  log_<X>.txt                          the run's training log
  preds_<X>_*.jsonl                    generated answers (runs A, B, C; Self-Instruct for L2)
figures/
  make_figures_and_tables.py           recomputes the paper's tables/statistics and redraws its figures from results/
  quality_cost.pdf, dev_curves.pdf, entropy.pdf
```

## Runs

| Run | Seed, epochs | Jobs | Wall-clock |
|---|---|---|---|
| A | 10, 3 | teacher evaluation, SFT, SeqKD (+ teacher generation) | 2.6 h |
| B | 10, 3 | FKL and RKL, live teacher | 1.4 h |
| C | 10, 3 | FKL from the live teacher's top 20 (truncation check) | 47 min |
| D | 10, 3 | build top-20 store, FKL-top20, RKL-top20 | 48 min |
| E | 10, 3 | FKL and RKL with no cross-entropy | 1.4 h |
| S2, S3 | 20 and 30, 3 | all six students, store rebuilt | 2.9 h each |
| L1 | 10, 20 | SFT, SeqKD | 2.7 h |
| L2, L3 | 10, 20 | FKL; RKL (live teacher) | 4.9 h each |

The log of run E was not saved; its `results_E.json` contains all its numbers.
Run A used an earlier copy of `kd_project_v1.py` without the download retries added after a Hugging Face error; the training code is identical.

## Reproducing the experiments on Kaggle

1. Create a Kaggle notebook and import the notebook from `notebooks/` (File → Import Notebook).
2. Settings: Accelerator **GPU T4 x2** (one GPU is used), Internet **On**.
3. For part 2 only: upload `data/seqkd_teacher_answers.jsonl` as a Kaggle dataset and add it under **Add Input**,
   so SeqKD reuses the teacher's answers instead of regenerating them (about 2 hours).
4. Set `RUN` (part 1) or `PRESET` (part 2) in the first code cell, then **Save Version → Save & Run All (Commit)**.
5. Results appear in the notebook's Output tab under `outputs/` (part 2: `outputs/<PRESET>/results_<PRESET>.json`). In this repository each run's files were renamed with the run name (for example `log_S2.txt`) so that every file name is unique.

Models and data are downloaded from the Hugging Face Hub: `MiniLLM/teacher-gpt2-1.5B`, `gpt2`, `MiniLLM/dolly`, `MiniLLM/self-inst`.

## Reproducing the paper's numbers and figures from the saved results

```
pip install matplotlib numpy scipy
python figures/make_figures_and_tables.py
```

This prints the 3-epoch table (mean ± std over seeds 10, 20, 30), the paired t-tests between forward and reverse KL,
and the entropy correlation, and redraws the three figures.

## Main results (DollyEval ROUGE-L, sampled)

| Student | 3 epochs (3 seeds) | 20 epochs (seed 10) |
|---|---|---|
| SFT | 18.3 ± 1.1 | 23.7 |
| SeqKD | 19.4 ± 0.9 | 23.8 |
| FKL | 18.8 ± 1.2 | 23.9 |
| RKL | 23.9 ± 0.8 | 24.8 |
| FKL-top20 | 20.2 ± 0.5 | — |
| RKL-top20 | 22.5 ± 0.6 | — |
| Teacher (1.5B) | 28.5 | |

Reference: Y. Gu, L. Dong, F. Wei, M. Huang, "MiniLLM: Knowledge Distillation of Large Language Models," ICLR 2024.
