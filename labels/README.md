# Labels in this folder

These labels are **AI-labelled**: an AI assistant read the texts and wrote them. No human checked them.
They can contain errors, so scores measured against them are only indicative.

`extraction_ai_labels.csv`: 60 test-month complaints drawn at random (seed in `config.py`), labelled on the
first 2,600 characters before the rules or the LLM were run on them.

- `channels`: channels the customer and the bank used to contact each other about the problem
  (phone, branch, online, email, letter including fax, chat). Contacts with a merchant do not count.
- `amounts`: every distinct dollar amount in the text.
- `main_amount`: the amount in dispute; empty if there is none or if it is ambiguous.
- `n_dates`: number of date mentions, including dates the CFPB redacted (XX/XX/XXXX). A year alone ("in 2025")
  was not counted, and the rules do not look for it either, so the perfect date score is not informative.

`topic_names_ai.csv`: short topic names written by the AI assistant from the top words of each topic.
