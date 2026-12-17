import numpy as np


def _cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return pairwise cosine similarities between rows of a and b."""
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)

    a_unit = a / np.maximum(a_norm, 1e-12)
    b_unit = b / np.maximum(b_norm, 1e-12)

    return a_unit @ b_unit.T


def compute_au(ref_emb: np.ndarray) -> float:
    """Compute aleatoric uncertainty from pairwise reference similarities."""
    return float(1.0 - _cosine_sim_matrix(ref_emb, ref_emb).mean())


def compute_tu(ref_emb: np.ndarray, aux_embs: np.ndarray, au: float) -> float:
    """Compute total uncertainty, falling back to AU without auxiliary models."""
    if aux_embs.shape[0] == 0:
        return au

    cross_model_means = [_cosine_sim_matrix(ref_emb, model_emb).mean() for model_emb in aux_embs]
    return float(1.0 - np.mean(cross_model_means))


def compute_uq_metrics(ref_emb: np.ndarray, aux_embs: list[np.ndarray] | np.ndarray) -> dict:
    """Compute empirical aleatoric, total, and epistemic uncertainty."""
    ref_emb = np.asarray(ref_emb)
    if ref_emb.ndim != 2 or any(size == 0 for size in ref_emb.shape):
        raise ValueError("ref_emb must have shape (n, d) with n and d greater than 0")

    if isinstance(aux_embs, np.ndarray):
        aux_array = aux_embs
    elif len(aux_embs) == 0:
        aux_array = np.empty((0, *ref_emb.shape), dtype=ref_emb.dtype)
    else:
        aux_array = np.stack(aux_embs)

    if aux_array.ndim != 3 or aux_array.shape[1:] != ref_emb.shape:
        raise ValueError("aux_embs must have shape (m, n, d) matching ref_emb")

    au = compute_au(ref_emb)
    tu = compute_tu(ref_emb, aux_array, au)
    eu = tu - au

    return {"au": au, "tu": tu, "eu": eu}


def get_uncertainty_level(tu: float, tau_low: float = 0.25, tau_high: float = 0.55) -> str:
    if tu < tau_low:
        return "low"
    if tu < tau_high:
        return "moderate"
    return "high"
