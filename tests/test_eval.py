import numpy as np
import pytest

from galaxy_atlas.data.gzdecals import ANSWER_COLUMNS, QUESTIONS, question_slices, vote_fractions
from galaxy_atlas.eval.knn import knn_accuracy
from galaxy_atlas.eval.label_efficiency import label_efficiency, summarise
from galaxy_atlas.eval.linear_probe import classification_probe, vote_probe, vote_r2
from galaxy_atlas.eval.retrieval import map_at_k


def clusters(n_per=60, n_classes=5, dim=16, spread=0.3, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_classes, dim)) * 3
    y = np.repeat(np.arange(n_classes), n_per)
    x = centres[y] + spread * rng.normal(size=(len(y), dim))
    perm = rng.permutation(len(y))
    return x[perm].astype(np.float32), y[perm]


def synthetic_votes(n=3000, dim=32, seed=0):
    """Embeddings whose linear projection sets the true answer probabilities per question."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype(np.float32)
    w = rng.normal(size=(dim, len(ANSWER_COLUMNS))) * 0.6
    logits = x @ w
    counts = np.zeros_like(logits)
    for _, sl in question_slices():
        p = np.exp(logits[:, sl] - logits[:, sl].max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        n_votes = rng.integers(5, 40, size=n)
        counts[:, sl] = np.stack([rng.multinomial(k, pi) for k, pi in zip(n_votes, p, strict=True)])
    return x, counts.astype(np.float32)


def test_knn_separable_clusters_and_chance_on_noise():
    x, y = clusters()
    acc = knn_accuracy(x[:200], y[:200], x[200:], y[200:], ks=(1, 20), device="cpu")
    assert acc["knn_top1_k1"] == 1.0 and acc["knn_top1_k20"] == 1.0
    rng = np.random.default_rng(1)
    noise = rng.normal(size=x.shape).astype(np.float32)
    acc = knn_accuracy(noise[:200], y[:200], noise[200:], y[200:], ks=(20,), device="cpu")
    assert acc["knn_top1_k20"] < 0.45  # 5 classes → chance is 0.2


def test_map_at_k_perfect_and_self_exclusion():
    x, y = clusters(n_per=30)
    r = map_at_k(x, y, x, y, k=12, exclude_self=True, device="cpu")
    assert r["map_at_12"] == pytest.approx(1.0) and r["precision_at_12"] == pytest.approx(1.0)
    # Without exclusion, a duplicate gallery must still give 1.0 (self is a correct hit).
    assert map_at_k(x, y, x, y, k=12, device="cpu")["map_at_12"] == pytest.approx(1.0)


def test_map_at_k_known_value():
    # Query class 0; gallery ranked by similarity: hit, miss, hit. 2 relevant in gallery.
    q = np.array([[1.0, 0.0]])
    g = np.array([[1.0, 0.0], [0.9, 0.3], [0.8, 0.6]])
    r = map_at_k(q, np.array([0]), g, np.array([0, 1, 0]), k=3, device="cpu")
    assert r["map_at_3"] == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_classification_probe_learns():
    x, y = clusters(n_per=80, spread=1.0)
    r = classification_probe(
        x[:250],
        y[:250],
        x[250:320],
        y[250:320],
        x[320:],
        y[320:],
        epochs=30,
        weight_decays=(0.0, 1e-3),
        device="cpu",
    )
    assert r["probe_top1"] > 0.9


def test_vote_fractions_handles_unreached_questions():
    counts = np.zeros((2, len(ANSWER_COLUMNS)))
    counts[0, :3] = [6, 3, 1]  # only the first question answered
    frac, totals = vote_fractions(counts)
    assert frac[0, :3] == pytest.approx([0.6, 0.3, 0.1])
    assert np.isnan(frac[0, 3:]).all() and np.isnan(frac[1]).all()
    assert totals[0, 0] == 10 and totals.shape == (2, len(QUESTIONS))


def test_vote_probe_recovers_linear_signal():
    x, c = synthetic_votes()
    r = vote_probe(
        x[:2000],
        c[:2000],
        x[2000:2500],
        c[2000:2500],
        x[2500:],
        c[2500:],
        epochs=40,
        weight_decays=(0.0,),
        batch_size=256,
        lr=1e-2,
        device="cpu",
    )
    assert r["r2_mean"] > 0.6, r
    assert all(f"r2_{q}" in r for q in QUESTIONS)


def test_vote_r2_perfect_prediction():
    _, c = synthetic_votes(n=200)
    frac, _ = vote_fractions(c)
    assert vote_r2(np.nan_to_num(frac), c)["r2_mean"] == pytest.approx(1.0)


def test_label_efficiency_grid_and_summary():
    x, y = clusters(n_per=100, spread=1.0)
    rows = label_efficiency(
        classification_probe,
        x[:400],
        y[:400],
        (x[400:450], y[400:450], x[450:], y[450:]),
        fractions=(0.1, 1.0),
        seeds=(0, 1),
        epochs=10,
        weight_decays=(0.0,),
        device="cpu",
    )
    assert len(rows) == 4
    assert {r["n_train"] for r in rows if r["label_fraction"] == 1.0} == {400}
    s = summarise(rows, "probe_top1")
    assert set(s) == {0.1, 1.0} and s[1.0][0] >= s[0.1][0] - 0.05
