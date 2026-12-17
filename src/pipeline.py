from .models import embed_texts, prompt_is_medical, sample_ensemble
from .uq import compute_uq_metrics

REF_MODEL = "llama3.1:8b"
AUX_MODELS = ["qwen2.5:7b", "mistral:7b"]


def run_cdss(prompt: str) -> dict:
    if not prompt_is_medical(prompt=prompt):
        return {"is_medical": False}

    responses = sample_ensemble(ref_model=REF_MODEL, aux_models=AUX_MODELS, prompt=prompt)

    ref_emb = embed_texts(texts=responses["ref_responses"])
    aux_embs = [embed_texts(texts=responses) for responses in responses["aux_responses"].values()]

    uq_metrics = compute_uq_metrics(ref_emb, aux_embs)

    return {
        "is_medical": True,
        "answer": responses["ref_responses"][0],
        "ref_responses": responses["ref_responses"],
        "aux_responses": responses["aux_responses"],
        **uq_metrics,
    }


if __name__ == "__main__":
    result = run_cdss("What is the first-line pharmacotherapy for type 2 diabetes?")
    print(result)
