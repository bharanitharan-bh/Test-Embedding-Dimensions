from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import MODEL_NAME


@lru_cache(maxsize=1)
def get_model():
    """Load the model once and reuse it."""
    return SentenceTransformer(MODEL_NAME)


def generate_embedding(text: str):
    if not text.strip():
        raise ValueError("Text must not be empty")
    return get_model().encode(text)


if __name__ == "__main__":
    vector = generate_embedding("Hello, embeddings!")
    print("Dimension:", len(vector))
    print("First 5 values:", vector[:5])
