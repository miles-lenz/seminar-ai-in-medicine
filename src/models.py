from functools import lru_cache

import httpx
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer("all-mpnet-base-v2")


def prompt_is_medical(prompt: str, model: str = "tev1:0.8b", threshold: float = 0.5) -> bool:
    resp = httpx.post(
        "http://localhost:11434/v1/systemone",
        json={
            "model": model,
            "state": prompt,
            "questions": {
                "is_medical": {
                    "type": "noul",
                    "instructions": "Is this a clinical, medical, or healthcare-related question?",
                }
            },
        },
        timeout=90.0,
    )
    resp.raise_for_status()
    return float(resp.json()["answers"]["is_medical"]["noul"]) >= threshold


def sample_model(model: str, prompt: str, n_samples: int = 2) -> list:
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")

    client = get_client()

    responses = []
    for _ in range(n_samples):
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            n=n_samples,
            temperature=0.7,
            max_tokens=150,
        )
        responses.append(response.choices[0].message.content)

    return responses


def sample_ensemble(ref_model: str, aux_models: list[str], prompt: str, n_samples: int = 2) -> dict:
    return {
        "ref_responses": sample_model(ref_model, prompt, n_samples),
        "aux_responses": {model: sample_model(model, prompt, n_samples) for model in aux_models},
    }


def embed_texts(texts: list[str]) -> np.ndarray:
    embedding_model = get_embedding_model()
    return embedding_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
