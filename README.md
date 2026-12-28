# complaints-insight

What do bank account and credit card customers complain about, what changed, and can a simple model sort the
complaints? Personal project by Georges Parfait Djimefo Kapen, built with AI assistance. It was not done for an
employer and is not used by anyone in production.

![Dashboard](docs/dashboard.png)

## Data

Complaint narratives published by the US Consumer Financial Protection Bureau (CFPB), already redacted by it:
[Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).
CFPB information is in the [public domain](https://www.consumerfinance.gov/privacy/website-privacy-policy/). The CFPB
warns that complaints are [not a statistical sample](https://www.consumerfinance.gov/data-research/consumer-complaints/)
of consumers' experiences.

Two products, October 2024 to July 2026: 151,298 narratives. DuckDB SQL (`sql/`) prepares them; 494 very short texts
and 11,196 near-duplicates are removed, which leaves 139,608. No complaint text is committed.

## Method

- **Split by date**: train to December 2025 (98,576), validation January and February 2026 (11,332), test March to
  July 2026 (29,700). [PROTOCOL.md](PROTOCOL.md) was committed before any test prediction, with the changes made on the way.
- **Issue classifier**: 15 issues, chosen by the consumer on the form. TF-IDF + linear model, MiniLM embeddings +
  linear model, and a small open-weight LLM with a prompt and enforced JSON, on CPU. The LLM sees 500 test complaints.
- **Topics**: NMF; the number of topics comes from a stability check on 5 disjoint folds.
- **Emerging topics**: each topic-month against the 6 previous months, with Benjamini-Hochberg correction, a placebo
  test and a check of the detection rate on **synthetic** counts.
- **Extraction**: dollar amounts, contact channels, date mentions; rules against the LLM.

## Results

Intervals are 95% bootstrap intervals. Macro-F1 gives each issue the same weight.

<!-- results: written by report.py -->
| Model | Macro-F1, all 29,700 | Accuracy, all | Macro-F1, same 500 | Accuracy, same 500 |
|---|---|---|---|---|
| TF-IDF + linear SVM | 0.580 [0.572, 0.587] | 0.629 [0.624, 0.635] | 0.576 [0.510, 0.622] | 0.634 [0.592, 0.672] |
| MiniLM embeddings + logistic regression | 0.543 [0.534, 0.551] | 0.618 [0.613, 0.624] | 0.508 [0.439, 0.555] | 0.618 [0.574, 0.662] |
| TF-IDF + Naive Bayes | 0.434 [0.425, 0.442] | 0.561 [0.556, 0.567] | 0.408 [0.347, 0.457] | 0.570 [0.526, 0.614] |
| Qwen3-4B, zero-shot | not run | not run | 0.333 [0.258, 0.383] | 0.376 [0.336, 0.418] |
| Majority class | 0.030 [0.030, 0.031] | 0.296 [0.291, 0.302] | 0.030 [0.027, 0.033] | 0.292 [0.252, 0.330] |

| Paired difference | Macro-F1 | Accuracy |
|---|---|---|
| TF-IDF + linear SVM - MiniLM embeddings + logistic regression (all 29,700) | 0.037 [0.030, 0.044] | 0.011 [0.006, 0.016] |
| TF-IDF + linear SVM - TF-IDF + Naive Bayes (all 29,700) | 0.146 [0.138, 0.155] | 0.068 [0.063, 0.073] |
| TF-IDF + linear SVM - Qwen3-4B, zero-shot (same 500) | 0.243 [0.170, 0.322] | 0.258 [0.206, 0.308] |
| MiniLM embeddings + logistic regression - Qwen3-4B, zero-shot (same 500) | 0.175 [0.108, 0.252] | 0.242 [0.188, 0.292] |

SVM trained on fewer labels, scored on the same 500 complaints (mean of 3 draws):

| Labels | 150 | 500 | 1,500 | 5,000 | 20,000 |
|---|---|---|---|---|---|
| Macro-F1 | 0.250 | 0.379 | 0.459 | 0.512 | 0.556 |
| Accuracy | 0.408 | 0.515 | 0.561 | 0.585 | 0.628 |

Extraction, F1 on 60 **AI-labelled** complaints:

| Field | Rules | LLM |
|---|---|---|
| Amount in dispute (rule: largest amount) | 0.86 [0.74, 0.96] | 0.83 [0.69, 0.94] |
| Contact channels | 0.75 [0.64, 0.84] | 0.38 [0.29, 0.46] |

The rules also find every labelled dollar amount (F1 1.00) and date mention. This proves little: the CFPB writes both in a fixed format, and the labels follow that format.
<!-- end of results -->

Findings shown on the dashboard:

1. **January 2025 was an incident, not a trend.** Complaints about missing direct deposits and copied letters about
   overdraft fees jumped. The first burst matches the
   [Capital One outage](https://www.cnn.com/2025/01/17/business/capital-one-outage-direct-deposits) caused by its
   [vendor FIS](https://www.bankingdive.com/news/capital-one-outage-fis-bank-of-oklahoma-citi/737847/). The dates match;
   this is not a causal proof.
2. **No other topic rose clearly**: 450 topic-months tested, 18 unusual before correction, 0 after. The test finds
   about 83% of doublings but only 26.5% of 1.5-times rises (synthetic counts).
3. **A simple model wins, but makes errors**: TF-IDF + linear SVM beats the embeddings and the zero-shot LLM. About 37%
   of its answers still differ from the consumer's choice. The SVM learned from 109,908 labels and the LLM from none;
   with 500 labels the SVM already scores higher on average (0.379 against 0.333).

## Limits

- Complaints are not a representative sample of customers. Volumes also follow news and template campaigns.
- The issue label is the consumer's own choice and is noisy: several issues overlap, which limits every model.
- The LLM is small, 4-bit, not fine-tuned and judged on 500 complaints, with five model and prompt combinations tried.
  This says nothing about larger or fine-tuned models.
- Topics are approximate: 3 of 30 have a stability below 0.4, and some describe a writing style rather than a
  problem. Reworded copies of the same letter survive the duplicate filter (one letter about overdraft fees forms a topic).
- The first emerging-topic test was too weak and was replaced; the January check was added after seeing the burst.
- Extraction labels and topic names come from an AI assistant and no human checked them. Dates are mostly redacted by
  the CFPB, so they are only counted.
- Sentiment was not studied: there are no sentiment labels to check it against.

## Run it

Linux x64, Python 3.12, about 8 GB of memory. The first command downloads data and models and takes about 3 hours
on 4 CPU cores. A full rerun from a clean clone gave the same tables; 4 of 750 LLM validation answers changed. The dashboard only needs the committed result files.

```bash
make reproduce    # install, test, download, train, evaluate, write results/
make dashboard    # open the dashboard (after `make setup`)
```

Models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) and
[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF), all Apache-2.0, run with
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Code: MIT licence.
