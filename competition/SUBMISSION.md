# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter
- Team lead: @vedssharma
- Branch of the public fork that holds the final code: work

## What changed and why

I added a text-to-SQL task under `text2sql/`: 12 domains of seeded SQLite databases, 34 question templates, and a
reward that executes the model's query and compares its result with the reference query's. I sampled 8 low-effort
answers from gpt-oss-20b through OpenRouter for 4,800 questions from the 19 hardest templates. I kept only the correct
ones, 7,323 conversations (`text2sql/prepare_sft.py`), and fine-tuned on them with Halo's SFT trainer on one 8x B200
node (`text2sql/configs/sft-gptoss-20b-text2sql-rft.yaml`: EP=8, FA4, live frozen attention sinks, loss on the final
channel only). This is rejection-sampling fine-tuning, not RL. Three offline-GRPO runs on the same completions all
lowered accuracy. One cause is Halo's default `quantile_norm` advantages, which on binary rewards do not sum to zero
within a group (`text2sql/results/README.md`).

## Result

Execution-match accuracy on 400 held-out questions from 4 domains that no training question uses, averaged over
sampling seeds 0, 1 and 2:

| | Base (unsloth/gpt-oss-20b-BF16) | Fine-tuned, final checkpoint (step 113) |
|---|---|---|
| Accuracy, 3 seeds | 87.33% | 93.25% |
| Seed 0 / 1 / 2 | 87.25 / 88.75 / 86.0 | 94.0 / 92.25 / 93.5 |
| 296 hard questions | 84.01% | 91.67% |
| car_rental / events / real_estate / streaming | 86.0 / 89.0 / 87.0 / 87.33 | 93.33 / 93.33 / 93.0 / 93.33 |
| SQL fails to execute, of 1,200 replies | 79 | 36 |
| Wrong result, of 1,200 replies | 73 | 45 |
| Mean completion tokens | 218.5 | 308.1 |
| Rerun with the reproduce command: accuracy, 3 seeds | 85.42% | 94.0% |
| Rerun: 296 hard questions | 81.19% | 92.79% |
| Rerun: SQL fails to execute, of 1,200 replies | 82 | 30 |

How it was measured: both models were served by the same command on one B200, in Halo's
`halo:vllm-0.32.0-1.3.0` image. Settings: harmony template, Halo's gpt-oss reasoning parser, reasoning effort low,
temperature 1.0, max_tokens 4096. The training seed is 42. I chose the final checkpoint before scoring any checkpoint.
Seeded sampling under concurrent batching is not bit-exact, so a rerun with the same seeds lands within a couple of
points. The rerun rows come from the reproduce command itself.

## How to reproduce

```bash
python3 -m text2sql.serve_eval --model vedssharma/gpt-oss-20b-text2sql-rft --out /tmp/text2sql-eval/sft.json
```

Run it from the repository root in Halo's vLLM image on one GPU (measured on B200). For the base model, pass
`--model unsloth/gpt-oss-20b-BF16`. The fine-tuned model is
[vedssharma/gpt-oss-20b-text2sql-rft](https://huggingface.co/vedssharma/gpt-oss-20b-text2sql-rft), and its training
data is [vedssharma/halo-text2sql-rft](https://huggingface.co/datasets/vedssharma/halo-text2sql-rft). The command rebuilds the eval questions and databases from seeds,
needs no token, and writes outside the repository. It took 5.4 minutes with the weights already cached, not counting the download. Training ran with
`modal run text2sql/modal_train.py --run-name rft --config sft-gptoss-20b-text2sql-rft.yaml`, which runs Halo's
`scripts/training/sft.py` with that config under `torchrun` on 8 B200s.

## What it builds on

- Halo's gpt-oss-20b SFT recipe, `examples/sft/gptoss/gptoss-20b-multinode-ep.yaml`
  ([whitecircle/halo](https://github.com/whitecircle/halo)). It is the starting point of
  `text2sql/configs/sft-gptoss-20b-text2sql-rft.yaml`, whose comments mark each change.
- [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16), Unsloth's BF16 copy of
  openai/gpt-oss-20b. It holds the weights that were trained and the base model that was measured.

Everything under `text2sql/` is new.

## Limits

This covers one task family: synthetic schemas and 34 templates. The eval domains are new to the model, but the question
shapes are not. I measured at reasoning effort low only. Three templates got worse: year_over_year_change 100 -> 76.67,
rolling_average 85.19 -> 74.07, and best_in_each_group 96.67 -> 86.67. Answers are about 41% longer. I ran no
general-capability check outside text-to-SQL, and I measured against the BF16 copy, not the MXFP4 release.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @vedssharma, 2026-12-01
