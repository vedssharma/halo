# Teaching gpt-oss-20b better SQL with its own right answers

**White Circle Halo Competition, track `ft-gpt-oss`.** Team lead: @vedssharma

gpt-oss-20b already writes correct SQL for most questions about a database. I fine-tuned it with Halo on the
answers it gets right to the questions it finds hard, and it went from **87.33% to 93.25%** on 400 held-out questions
over 4 database domains it never trained on (3 sampling seeds each). On the hardest questions it went from 84.01% to
91.67%, and its queries fail to execute less than half as often. Three runs of offline GRPO on the same samples
first made the model worse. One of the causes was a sign problem in Halo's default advantage normalization on binary
rewards; finding it is part of this writeup.

- Model: [vedssharma/gpt-oss-20b-text2sql-rft](https://huggingface.co/vedssharma/gpt-oss-20b-text2sql-rft)
- Training data: [vedssharma/halo-text2sql-rft](https://huggingface.co/datasets/vedssharma/halo-text2sql-rft)
- Code: the `text2sql/` folder of [vedssharma/halo](https://github.com/vedssharma/halo), branch `work`

## The task

Text-to-SQL is useful to anyone who has a database and a question, and it can be checked exactly: run the model's
query, run a reference query, compare the results. No judge model and no partial credit.

`text2sql/` builds the whole task from seeds, with only the Python standard library:

- **12 domains** (an online store, a library, a clinic, an airline, a university, a hotel, a gym, food delivery, car
  rental, streaming, real estate, events), each a SQLite schema with realistic columns, dates and NULLs.
  A seed gives a database; the same seed always gives the same database.
- **34 question templates**, from counting and filtering to multi-step questions: running totals, retention, cohorts,
  medians, year-over-year change, top-N per group, rolling averages. Each produces a natural-language question and a
  reference query. 19 of them are the hard, multi-step ones.
- **A reward** that extracts the query from the answer, runs it with a timeout, and compares the result with the
  reference: rows in any order unless the question asks for one, columns in any order, numbers rounded to 2 decimals. A query
  is right (1.0) or not (0.0).
- **A held-out split.** Training questions come from 8 domains; eval questions come from the other 4 (car rental,
  streaming, real estate, events) and from database seeds starting at 1,000,000. No training prompt shares a schema,
  a database or a question with the eval.

The eval is 400 questions (40 databases, 10 questions each), 296 of them from hard templates, each answered once per
sampling seed (0, 1, 2) at reasoning effort low, temperature 1.0, up to 4,096 tokens. Every model goes through the same
command, `python3 -m text2sql.serve_eval`, which serves it with vLLM in Halo's image
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one GPU, with the harmony chat template and Halo's gpt-oss
reasoning parser, so that only the final answer is graded.

## Sampling the data

I built 4,800 training questions from the 19 hard templates (400 databases, 12 questions each) and asked
`openai/gpt-oss-20b` through OpenRouter (pinned to its DeepInfra provider) for 8 answers to each at reasoning effort low: 38,400 answers, 86.48% of them
right. 2,251 questions were solved by all 8 answers, 5 by none, and 2,544 by some: the questions where the model
sometimes fails are where there is something to learn.

## What did not work: offline GRPO

Halo has an offline GRPO trainer, which learns from groups of pre-sampled answers with their rewards, and that is
exactly what I had. I trained on the 2,543 mixed groups on one node of 8 B200s. All three runs lowered accuracy
(scores on the eval at seed 0 unless noted; the base model scores 87.25 at seed 0):

| Run | Settings | Eval accuracy |
|---|---|---|
| v1 | Halo's gpt-oss offline-GRPO recipe: learning rate 5e-6, no KL, log-prob floor ramped from -0.5 to -3 | 11.25% (3 seeds) at step 302: the reasoning degenerates into gibberish |
| v2 | KL 0.1 to the base model, fixed floor -1, learning rate 1e-6 | 56.75% at step 100, 20.75% at step 200 |
| v3 | v2 with `z_norm` advantages instead of `quantile_norm` | 82.00% at step 50, 69.25% at step 100 |

A 3-step smoke run scored 90.00%, so the pipeline from training to checkpoint to vLLM was sound; the runs themselves
drifted. The warning sign was the same each time: the mean log-probability of the *correct* answers fell steadily from
the first steps, so the model was being pushed away from answers it should have kept.

Looking for the cause, I found that `quantile_norm`, Halo's default way of turning a group's rewards into advantages,
does not give advantages that sum to zero when rewards are binary. A group with 7 of 8 answers right sums to -0.43, so
the update pushes the whole group down. 87% of my training groups summed negative (-806 over the dataset), which
matches the drift. `z_norm` sums to zero, but v3 still drifted, more slowly. Rather than keep tuning a method that
spends most of its signal pushing down wrong answers, I switched to one that only pulls up right ones.
`text2sql/modal_train.py` now stops a run when the correct answers' log-probability falls more than 0.05 below where it
started.

## What worked: rejection-sampling fine-tuning

The model's own right answers are already in its distribution, so fine-tuning on them is a small, safe step: it
makes the model more consistent at what it can already sometimes do.

- **Data** (`text2sql/prepare_sft.py`): from each question, up to 2 correct answers if the model sometimes misses it,
  1 if it always solves it, none if it never does; answers with leaked harmony control tokens are dropped. 7,323
  conversations, each the prompt and one assistant turn with its reasoning and its SQL.
- **Training**: Halo 1.3.0's SFT trainer on one node of 8 B200s, from Halo's gpt-oss-20b SFT recipe
  (`text2sql/configs/sft-gptoss-20b-text2sql-rft.yaml`, with each change marked): expert parallelism 8,
  FlashAttention 4, the attention sinks kept live and frozen (as vLLM serves them), the harmony template that vLLM
  serves, reasoning effort low. The loss covers the final channel only, the SQL, with the reasoning as context.
  Learning rate 2e-6 with cosine decay and 10 warmup steps, 64 conversations per step, one epoch: 113 steps, 380
  seconds of training.

I scored the final checkpoint, chosen before any checkpoint was scored, on all three seeds.

## Results

| | Base (unsloth/gpt-oss-20b-BF16) | Fine-tuned |
|---|---|---|
| Accuracy, 3 seeds | 87.33% ± 1.38 | **93.25% ± 0.90** |
| Seed 0 / 1 / 2 | 87.25 / 88.75 / 86.0 | 94.0 / 92.25 / 93.5 |
| 296 hard questions | 84.01% ± 1.86 | **91.67% ± 1.92** |
| car_rental / events / real_estate / streaming | 86.0 / 89.0 / 87.0 / 87.33 | 93.33 / 93.33 / 93.0 / 93.33 |
| SQL fails to execute, of 1,200 replies | 79 | 36 |
| Wrong result, of 1,200 replies | 73 | 45 |
| Mean completion tokens | 218.5 | 308.1 |

The gain is the same in every held-out domain. The largest gains are on the templates the base model found hardest:
running_total 55.56 → 83.33, first_activity_cohorts 61.11 → 87.04, median_value 57.69 → 82.05, children_per_parent
74.07 → 92.59, share_of_total 81.48 → 100, retention 77.33 → 94.67. Three templates got worse: year_over_year_change
100 → 76.67, rolling_average 85.19 → 74.07, best_in_each_group 96.67 → 86.67.

Two checks on these numbers:

- **A rerun.** Running the eval command again on both models gave 85.42% for the base model and 94.00% for the
  fine-tuned one (hard questions 81.19% and 92.79%). Seeded sampling in vLLM under concurrent batching is not
  bit-exact, so the same seeds give somewhat different answers; the gap held.
- **No checkpoint picking.** Step 40 of the same run scored higher, 94.58% ± 0.76 on the same seeds. I report the
  final checkpoint anyway, since picking the best checkpoint on the eval set would inflate the result.

## Reproduce

From the repository root, in Halo's vLLM image on one GPU, with no token:

```bash
python3 -m text2sql.serve_eval --model vedssharma/gpt-oss-20b-text2sql-rft --out /tmp/text2sql-eval/sft.json
python3 -m text2sql.serve_eval --model unsloth/gpt-oss-20b-BF16 --out /tmp/text2sql-eval/base.json
```

They took 5.3 and 5.4 minutes on one B200 with the weights already downloaded. To rebuild the data and retrain:

```bash
python -m text2sql.dataset --split train --dbs 400 --per-db 12 --templates hard --out data/text2sql/train-hard.jsonl
python -m text2sql.collect --questions data/text2sql/train-hard.jsonl --out data/text2sql/groups-hard.jsonl \
    --base-url https://openrouter.ai/api/v1 --model openai/gpt-oss-20b --api-key-env OPENROUTER_API_KEY --style openrouter \
    --reasoning-effort low --n 8 --extra-body '{"provider": {"order": ["DeepInfra"], "allow_fallbacks": false}}'
python -m text2sql.prepare_sft --groups data/text2sql/groups-hard.jsonl --out data/text2sql/train-sft.jsonl
modal run text2sql/modal_train.py --run-name rft --config sft-gptoss-20b-text2sql-rft.yaml
```

The last line runs `torchrun --nproc_per_node=8 scripts/training/sft.py` with that config in Halo's
`blackwell-1.3.0` image; any node of 8 Blackwell GPUs with Halo 1.3.0 can run it directly.

## Platforms used

- **Modal**: every GPU job, $75.68 in all. Training ran on one node of 8 B200s in Halo's `blackwell-1.3.0` image:
  the fine-tuning run that produced the model cost $8.31; the smoke test and the three offline-GRPO runs cost $56.74.
  Every eval ran on one B200 in Halo's vLLM image ($9.24 for all of them), and the checkpoint went from Modal straight
  to Hugging Face ($1.35). The model weights, data, checkpoints and eval results lived on a Modal Volume.
- **OpenRouter**: sampling the 38,400 training answers from `openai/gpt-oss-20b`, and the first base-model evals
  before the vLLM harness existed: $1.89 in all.
- **Hugging Face**: hosting the model, the dataset and this writeup.

## Third-party materials

- [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), in Unsloth's BF16 copy
  [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16): the model trained and the baseline.
- [Halo](https://github.com/whitecircle/halo) 1.3.0: the SFT and offline-GRPO trainers, the gpt-oss SFT recipe the
  config starts from, the harmony chat template, and the training and vLLM images.
- Everything under `text2sql/` (the domains, databases, templates, reward, eval, data pipeline and Modal launchers) is
  new. I wrote it with Claude Code (Claude Opus 5.5).

## Limits

- One task family. The eval domains are new to the model, but the question shapes come from the same 34 templates;
  real databases and real questions are messier.
- Measured at reasoning effort low only, and against the BF16 copy, not the MXFP4 release.
- Answers got longer: 308.1 mean completion tokens against 218.5.
- Three templates regressed (above).
- I ran no check of general capability outside text-to-SQL.
