import pytest

from config import EMBEDDING_DIM
from embedder import generate_embedding, get_model


def test_embedding_dimension_matches_config():
    vector = generate_embedding("Test embedding dimensions")
    assert vector.shape == (EMBEDDING_DIM,)


def test_config_matches_model():
       assert get_model().get_embedding_dimension() == EMBEDDING_DIM


@pytest.mark.parametrize("text", ["a", "A longer sentence about food ordering. " * 50])
def test_dimension_does_not_depend_on_text_length(text):
    assert len(generate_embedding(text)) == EMBEDDING_DIM


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        generate_embedding("   ")
