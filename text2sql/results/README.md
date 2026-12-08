# text2sql results

Every number here comes from `text2sql/modal_eval.py`: the model served with Halo's vLLM image
(`halo:vllm-0.32.0-1.3.0`) on one Modal B200, the harmony chat template, reasoning effort low (checked in the rendered
prompt), temperature 1.0, scored by execution match on the 400 held-out questions over 4 domains no training run saw
(car rental, streaming, real estate, events). The JSON files beside this one are the eval summaries; the per-reply
files are on the `halo-runs` Modal Volume under `/evals`.

## Headline: rejection-sampling SFT (final checkpoint, step 113)

| Model | Accuracy (3 seeds) | Per seed (0 / 1 / 2) | Hard questions (296) | Execution errors |
|---|---|---|---|---|
| gpt-oss-20b (base) | 87.33 ± 1.38 | 87.25 / 88.75 / 86.00 | 84.01 ± 1.86 | 79 of 1,200 |
| + SFT on its own correct answers | **93.25 ± 0.90** | 94.00 / 92.25 / 93.50 | **91.67 ± 1.92** | 36 of 1,200 |

The final checkpoint was chosen before any checkpoint was scored. Step 40 scored 94.58 ± 0.76 on the same three seeds
(`rft-c40.json`); it is reported for completeness, not as the result, since picking it would select on the eval set.

Largest per-template gains: running_total 55.56 -> 83.33, first_activity_cohorts 61.11 -> 87.04, median_value
57.69 -> 82.05, children_per_parent 74.07 -> 92.59, share_of_total 81.48 -> 100, retention 77.33 -> 94.67.
Regressions: year_over_year_change 100 -> 76.67, rolling_average 85.19 -> 74.07, best_in_each_group 96.67 -> 86.67,
peak_month 100 -> 96.30, filtered_join_total 100 -> 97.62, average_total_including_zero 91.67 -> 89.58.

## Offline GRPO runs, all of which lowered accuracy

| Run | Change from the previous run | Result |
|---|---|---|
| v1 | Halo's gpt-oss offline-GRPO recipe (lr 5e-6, no KL, floor ramped -0.5 to -3) | 11.25 ± 4.09 at step 302 (3 seeds): reasoning degenerates to gibberish |
| v2 | KL 0.1 to the base, fixed floor -1, lr 1e-6 | 56.75 at step 100, 20.75 at step 200 (seed 0): final answers garbled |
| v3 | z_norm advantages instead of quantile_norm | 82.00 at step 50, 69.25 at step 100 (seed 0); stopped by the collapse guard |

`quantile_norm` (Halo's default) group advantages do not sum to zero on binary rewards: a group with 7 of 8 right
sums to -0.43, and 87% of the training groups summed negative (-806 over the dataset). `z_norm` fixes the sign, yet v3
still degraded. The 3-step smoke checkpoint scored 90.00 (seed 0), so checkpoint export and serving are sound.

## Rerun with the submission's eval command

`python3 -m text2sql.serve_eval` (the command in `competition/submission.yaml`), run again on Modal through
`modal_eval.py` on the same two models and seeds: base 85.42 ± 1.61 (seeds 84.75 / 84.25 / 87.25), fine-tuned
94.00 ± 1.80 (92.00 / 95.50 / 94.50); hard questions 81.19 against 92.79; execution errors 82 against 30. Seeded
sampling under concurrent batching is not bit-exact, so the same seeds give different per-seed scores. Each run took
5.4 and 5.3 minutes on one B200 with the weights cached (`repro-*.json`). Training and eval logs are in `logs/`.

## From the public Hub copy

The same command on `vedssharma/gpt-oss-20b-text2sql-rft`, downloaded from the Hub without a token after the repo was
made public: 94.33 ± 0.52 (seeds 94.50 / 93.75 / 94.75), hard questions 92.90 ± 0.89, execution errors 28, no
truncations. 8.2 minutes on one B200, including 2.6 minutes to download the weights (`public-hub.json`,
`logs/eval-public-hub.log`).
