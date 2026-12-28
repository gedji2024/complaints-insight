# Protocol (committed before the final test evaluation)

**Data.** CFPB Consumer Complaint Database Narratives Archive; products "Checking or savings account" and
"Credit card"; complaints received 2024-10-01 to 2026-07-31 with a published narrative of at least 10 words.
Near-duplicates (Jaccard >= 0.7 on 5-word sequences) are removed over the whole period, keeping the earliest.

**Target.** The issue chosen by the consumer on the form (public label). The six credit-reporting issue names
form one class. 15 classes in total. Product, company and sub-issue are never given to a model.

**Split by date received.** Train: Oct 2024 to Dec 2025. Validation: Jan to Feb 2026. Test: Mar to Jul 2026.

**Models.** Majority class; TF-IDF + Complement Naive Bayes; TF-IDF + linear SVM; MiniLM sentence embeddings +
logistic regression; one zero-shot open-weight LLM (4-bit) with enforced JSON. LLM candidates: Qwen2.5-1.5B-Instruct
with four prompts, and Qwen3-4B with the last of these prompts.
Settings and the LLM prompt are chosen by macro-F1 on validation only (LLM: fixed random 150 validation
complaints). The supervised models are then refitted on train + validation with those settings.

**Test evaluation, run once.**
- Primary metric: macro-F1 on the full test set. Secondary: accuracy.
- LLM: fixed random subsample of 500 test complaints; all models are compared on these same 500.
- 95% percentile bootstrap intervals (1,000 resamples of complaints), paired for differences.
- Comparisons: SVM - embeddings, SVM - Naive Bayes, SVM - LLM, embeddings - LLM.
- Learning curve: SVM with 150 to 20,000 labels (3 draws each), to see how many labels match the LLM.

**Extraction.** Rules written on training text; scored on 60 test-month complaints that are AI-labelled.

**Changes made on validation, before any test prediction.** The first three prompts on the 1.5B model reached only
0.13 to 0.24 accuracy on validation. A fourth prompt (issues grouped by product) and a larger model (Qwen3-4B) were
then added to give the LLM a fairer chance.

**Descriptive part (no held-out claim).** NMF topics on all kept complaints. Number of topics: the largest in
{10, 15, 20, 25, 30} whose top-10 words overlap (Jaccard, one-to-one matching) by at least 0.5 on average with
topics refitted on 5 disjoint folds. Emerging topic-month: one-sided quasi-binomial test against the previous
6 months, Benjamini-Hochberg q < 0.05 over all topic-months, and a share at least 1.25 times the baseline.
July 2026 is incomplete and is excluded. Placebo: 20 random shuffles of the months.

**Changes made to the descriptive part after a first look at the data.**
1. Company names were removed from the topic vocabulary, because several topics were only a bank's name.
2. The first test estimated the month-to-month dispersion separately for each topic. It flagged nothing, but on
   synthetic counts it found a 1.5-times rise in only 2.5% of runs. The dispersion is now shared between topics
   (or the topic's own value if larger). This choice was made on synthetic counts; the result on real data is still
   that nothing is flagged from April 2025 to June 2026.
3. January 2025 is too early for a 6-month baseline. A 3-month check was added after the burst had been seen.
