"""Sentence embeddings (all-MiniLM-L6-v2, Apache-2.0) for every kept complaint, on CPU."""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .config import INTERIM
from .prepare import DATASET

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDINGS = INTERIM / "embeddings.npy"


def main() -> None:
    texts = pd.read_parquet(DATASET, columns=["text"]).text.tolist()
    model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    model.max_seq_length = 256  # the model's own limit: longer complaints are cut
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(EMBEDDINGS, vectors.astype(np.float32))


if __name__ == "__main__":
    main()
