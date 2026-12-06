---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
base_model_relation: finetune
datasets:
- vedssharma/halo-text2sql-rft
language:
- en
pipeline_tag: text-generation
library_name: transformers
tags:
- text-to-sql
- sql
- gpt-oss
- halo
- rejection-sampling
- white-circle-halo-competition
---

# gpt-oss-20b, text-to-SQL (rejection-sampling SFT)

Made for the **White Circle Halo Competition** (track `ft-gpt-oss`). This is
[openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), in Unsloth's BF16 copy
[unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16), fine-tuned with
[Halo](https://github.com/whitecircle/halo) on its own correct answers to hard text-to-SQL questions: given the schema
of a SQLite database and a question, it writes one SQL query.

## Results

Execution-match accuracy on 400 held-out questions from 4 domains that no training question uses (car_rental,
events, real_estate, streaming), averaged over sampling seeds 0, 1 and 2:

| | Base (unsloth/gpt-oss-20b-BF16) | This model |
|---|---|---|
| Accuracy | 87.33% | **93.25%** |
| Seed 0 / 1 / 2 | 87.25 / 88.75 / 86.0 | 94.0 / 92.25 / 93.5 |
| 296 hard (multi-step) questions | 84.01% | **91.67%** |
| SQL fails to execute, of 1,200 replies | 79 | 36 |
| Mean completion tokens | 218.5 | 308.1 |

Both were served the same way: vLLM in Halo's image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one B200,
the harmony chat template, reasoning effort low, temperature 1.0, max_tokens 4096. A second run of the same eval
gave 85.42% for the base model and 94.0% for this one, since seeded sampling under concurrent batching is not
bit-exact. This is the final checkpoint of the run (step 113 of 113), chosen before any checkpoint was scored.

Three question templates got worse: year_over_year_change 100 -> 76.67, rolling_average 85.19 -> 74.07,
best_in_each_group 96.67 -> 86.67.

## Training

- Data: [vedssharma/halo-text2sql-rft](https://huggingface.co/datasets/vedssharma/halo-text2sql-rft), 7,323
  conversations. For 4,800 questions from the 19 hardest of 34 templates, the base model sampled 8 answers at
  reasoning effort low; up to 2 correct ones were kept per question it sometimes misses, 1 per question it always
  solves.
- Halo 1.3.0 SFT (`scripts/training/sft.py`) on one 8x B200 node: expert parallelism 8, FlashAttention 4, attention
  sinks live and frozen, loss on the final channel (the SQL) with the reasoning as context. Learning rate 2e-6,
  cosine, 10 warmup steps, 64 conversations per step, one epoch (113 steps), seed 42. Training took 380 seconds.
- Config: `text2sql/configs/sft-gptoss-20b-text2sql-rft.yaml` in the submission.

Offline GRPO on the same samples lowered accuracy in all three runs tried, which is why this model uses rejection
sampling instead.

## Use

The prompt format is the training data's: the schema in a `sql` code block, then the question; the model answers with
one query. Set reasoning effort low, the effort it was trained and measured at. It was measured only when served by the
eval command of the submission, which runs vLLM in Halo's vLLM image:

```bash
python3 -m text2sql.serve_eval --model vedssharma/gpt-oss-20b-text2sql-rft --out /tmp/text2sql-eval/scores.json
```

## Limits

One task family: synthetic SQLite schemas and 34 question templates, so the eval domains are new to the model but the
question shapes are not. Measured at reasoning effort low only. No general-capability check was run outside
text-to-SQL. Weights are BF16 (41.8 GB), not the MXFP4 of the original release.

## License

Apache-2.0, as gpt-oss-20b.
