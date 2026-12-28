# Protocol (committed before the final test evaluation)

**Data.** CFPB Consumer Complaint Database Narratives Archive; products "Checking or savings account" and
"Credit card"; complaints received 2024-10-01 to 2026-07-31 with a published narrative of at least 10 words.
Near-duplicates (Jaccard >= 0.7 on 5-word sequences) are removed over the whole period, keeping the earliest.

**Target.** The issue chosen by the consumer on the form (public label). The six credit-reporting issue names
form one class. 15 classes in total. Product, company and sub-issue are never given to a model.

**Split by date received.** Train: Oct 2024 to Dec 2025. Validation: Jan to Feb 2026. Test: Mar to Jul 2026.

**Models.** Majority class; TF-IDF + Complement Naive Bayes; TF-IDF + linear SVM; MiniLM sentence embeddings +
logistic regression; Qwen2.5-1.5B-Instruct (4-bit) zero-shot with enforced JSON.
Settings and the LLM prompt are chosen by macro-F1 on validation only (LLM: fixed random 150 validation
complaints). The supervised models are then refitted on train + validation with those settings.

**Test evaluation, run once.**
- Primary metric: macro-F1 on the full test set. Secondary: accuracy.
- LLM: fixed random subsample of 500 test complaints; all models are compared on these same 500.
- 95% percentile bootstrap intervals (1,000 resamples of complaints), paired for differences.
- Comparisons: SVM - embeddings, SVM - Naive Bayes, SVM - LLM, embeddings - LLM.
- Learning curve: SVM with 150 to 20,000 labels (3 draws each), to see how many labels match the LLM.

**Extraction.** Rules written on training text; scored on 60 test-month complaints that are AI-labelled.

**Descriptive part (no held-out claim).** NMF topics on all kept complaints. Number of topics: the largest in
{10, 15, 20, 25, 30} whose top-10 words overlap (Jaccard, one-to-one matching) by at least 0.5 on average with
topics refitted on 5 disjoint folds. Emerging topic-month: one-sided quasi-binomial test against the previous
6 months, Benjamini-Hochberg q < 0.05 over all topic-months, and a share at least 1.25 times the baseline.
July 2026 is incomplete and is excluded. Placebo: 20 random shuffles of the months.
