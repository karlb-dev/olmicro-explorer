"""Compare the same sparse and dense interventions with both training formats."""

import numpy as np

from ..method_lab import features as dictionary
from ..method_lab.intervene import encode


def fit(states, seed, device):
    # The dictionary fitter expects dimensions (row, cue, order, hidden). Both requests belong to one row.
    train, dev = states
    x = np.concatenate([train, dev]).reshape(-1, 1, 2, train.shape[-1])
    _, z, w, loss = dictionary.fit_dictionary(
        [x], np.arange(len(x)) < len(train) // 2, seed=seed, device=device
    )
    changes = np.abs(z[:, 0, 0] - z[:, 0, 1])
    screen = np.argsort(-changes[: len(train) // 2].mean(0), kind="stable")[:64]
    rank = changes[len(train) // 2 :, screen].mean(0)
    w["ix"] = screen[np.argsort(-rank, kind="stable")[:8]]
    diff = train[0::2] - train[1::2]
    w["pca"] = np.linalg.svd(diff, full_matrices=False)[2][:8]
    w["loss"] = np.asarray(loss)
    return w


def project(x, w):
    z = encode(x, w)
    scaled = (x - w["mu"][0]) / w["rho"][0]
    fit = 1 - np.square(z @ w["decoder"] - scaled).sum() / np.square(scaled).sum()
    swap = np.arange(len(x)) ^ 1
    delta = x[swap] - x
    diff = z[swap] - z
    # Decoder atoms have unit norm. Local choice uses observed code differences only.
    ranked = np.argsort(-np.abs(diff), axis=1, kind="stable")[:, :8]
    weights = np.take_along_axis(diff, ranked, axis=1)
    local = np.einsum("nk,nkd->nd", weights, w["decoder"][ranked]) * w["rho"][0]
    global8 = diff[:, w["ix"]] @ w["decoder"][w["ix"]] * w["rho"][0]
    dense = (delta @ w["pca"].T) @ w["pca"]
    return {
        "local": local,
        "fixed": global8,
        "dense": dense,
        "allCodes": diff @ w["decoder"] * w["rho"][0],
    }, {
        "fit": float(fit),
        "activation": (z > 0).sum(1).mean().item(),
        "feature": ranked[:, 0].tolist(),
        "magnitude": weights[:, 0].tolist(),
        "fixed": w["ix"].tolist(),
    }


def matched(changes):
    keys = ("word_local", "menu_local", "word_dense", "menu_dense")
    length = np.minimum.reduce([np.linalg.norm(changes[k], axis=1) for k in keys])
    rng = np.random.default_rng(829)
    noise = rng.standard_normal(changes[keys[0]][::2].shape, dtype="f")
    noise = np.stack([noise, -noise], axis=1).reshape(len(length), -1)
    return {
        k + "_scaled": dictionary.unit(noise if k == "noise" else changes[k])
        * length[:, None]
        for k in (*keys, "noise")
    }
