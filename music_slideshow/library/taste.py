"""Learned taste model: logistic regression on CLIP embeddings, blended with a reference-similarity prior.

Labels come ONLY from manual user decisions (kept library images vs manually rejected candidates). Synthetic
placeholders and auto/suggested decisions are never used. With few labels the prior dominates; the learned
model's weight grows with min(#keeps, #rejects) (config `triage.full_model_labels`). numpy only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .embcache import EmbCache
from .index import Library

FEATURE_SCALE = 8.0  # unit-norm embeddings are tiny; scale so the ridge penalty is sensible


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


@dataclass
class TasteModel:
    w: np.ndarray
    b: float
    mu: np.ndarray
    n_pos: int
    n_neg: int

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 25) -> TasteModel:
        """Class-balanced ridge logistic regression by IRLS."""
        y = np.asarray(y, float)
        mu = X.mean(axis=0)
        Z = (X - mu) * FEATURE_SCALE
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        sw = np.where(y == 1, 0.5 / max(n_pos, 1), 0.5 / max(n_neg, 1)) * len(y)
        Zb = np.hstack([Z, np.ones((len(Z), 1))])
        reg = np.eye(Zb.shape[1]) * l2
        reg[-1, -1] = 0.0
        beta = np.zeros(Zb.shape[1])
        for _ in range(iters):
            p = sigmoid(Zb @ beta)
            r = sw * p * (1 - p) + 1e-6
            grad = Zb.T @ (sw * (y - p)) - reg @ beta
            H = Zb.T @ (Zb * r[:, None]) + reg
            step = np.linalg.solve(H, grad)
            beta = beta + step
            if np.abs(step).max() < 1e-6:
                break
        return cls(beta[:-1], float(beta[-1]), mu, n_pos, n_neg)

    def prob(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(((X - self.mu) * FEATURE_SCALE) @ self.w + self.b)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=self.b, mu=self.mu, n_pos=self.n_pos, n_neg=self.n_neg)

    @classmethod
    def load(cls, path: Path) -> TasteModel | None:
        if not Path(path).exists():
            return None
        z = np.load(path, allow_pickle=False)
        return cls(z["w"], float(z["b"]), z["mu"], int(z["n_pos"]), int(z["n_neg"]))


def prior_prob(taste: np.ndarray, cfg: dict) -> np.ndarray:
    """Cold-start prior: reference similarity (`taste`) squashed through a sigmoid (config taste_prior)."""
    p = cfg.get("taste_prior", {})
    return sigmoid((np.asarray(taste) - p.get("center", 0.45)) / p.get("scale", 0.04))


def model_weight(model: TasteModel | None, cfg: dict) -> float:
    if model is None:
        return 0.0
    full = float(cfg.get("triage", {}).get("full_model_labels", 20))
    return min(1.0, min(model.n_pos, model.n_neg) / full)


def blended_prob(
    emb: np.ndarray, taste: np.ndarray, model: TasteModel | None, cfg: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(p_keep, prior, model_p). p_keep = (1-a)*prior + a*model, a grows with the label count."""
    prior = prior_prob(taste, cfg)
    if model is None:
        return prior, prior, None
    mp = model.prob(emb)
    a = model_weight(model, cfg)
    return (1 - a) * prior + a * mp, prior, mp


@dataclass
class Labels:
    X: np.ndarray
    y: np.ndarray
    ids: list[str]
    conflicts: list[str]  # keeps dropped because a junk detector fires strongly on them (likely mis-clicks)


def gather_labels(
    lib: Library,
    cand_dir: Path,
    cand_items: dict,
    cache: EmbCache,
    embedder,
    junk_check=None,
) -> Labels:
    """Manual keeps (+1) / manual rejects (0); `junk_check(X) -> bool array` drops conflicting keeps."""
    keys: list[str] = []
    paths: list[Path] = []
    ys: list[int] = []
    for cid, rec in lib.images.items():
        if rec.get("synthetic") or rec.get("label_source", "manual") != "manual":
            continue
        if not (rec.get("source") or {}).get("query"):
            continue
        f = lib.path_of(cid)
        if f.is_file():
            keys.append(cid)
            paths.append(f)
            ys.append(1)
    seen = set(keys)
    for r in lib.data["rejections"]:
        cid = r["id"]
        c = cand_items.get(cid)
        if r.get("auto") or cid in seen or not c:
            continue
        f = Path(cand_dir) / c["file"]
        if f.is_file():
            keys.append(cid)
            paths.append(f)
            ys.append(0)
            seen.add(cid)
    if not keys:
        return Labels(np.zeros((0, 1)), np.zeros(0), [], [])
    X = cache.get(keys, paths, embedder)
    y = np.array(ys)
    conflicts: list[str] = []
    if junk_check is not None:
        bad = np.asarray(junk_check(X)) & (y == 1)
        conflicts = [k for k, b in zip(keys, bad, strict=True) if b]
        X, y = X[~bad], y[~bad]
        keys = [k for k, b in zip(keys, bad, strict=True) if not b]
    return Labels(X, y, keys, conflicts)


def junk_checker(scorer, cfg: dict):
    """Rows whose embedding trips any junk auto-reject threshold (< 1) in scoring.yaml."""
    thr = {g: t for g, t in (cfg.get("junk_reject_prob") or {}).items() if t <= 1.0}

    def check(X: np.ndarray) -> np.ndarray:
        flags = scorer.flags_of(X)
        bad = np.zeros(len(X), bool)
        for g, t in thr.items():
            if g in flags:
                bad |= flags[g] >= t
        return bad

    return check


def train(
    lib: Library,
    cand_dir: Path,
    cand_items: dict,
    cache: EmbCache,
    embedder,
    cfg: dict,
    model_path: Path,
    scorer=None,
) -> TasteModel | None:
    """Fit on manual labels and persist to model_path (library/taste_model.npz). None if < 1 of each class."""
    lab = gather_labels(
        lib, cand_dir, cand_items, cache, embedder, junk_checker(scorer, cfg) if scorer is not None else None
    )
    if len(lab.y) == 0 or lab.y.min() == lab.y.max():
        Path(model_path).unlink(missing_ok=True)  # never keep a model trained on labels that are gone
        return None
    m = TasteModel.fit(lab.X, lab.y, l2=float(cfg.get("triage", {}).get("l2", 1.0)))
    m.save(model_path)
    meta = {"n_pos": m.n_pos, "n_neg": m.n_neg, "ids": lab.ids, "dropped_conflicting_keeps": lab.conflicts}
    Path(model_path).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return m


# -- MC-33 taste scorer: p_keep for review sheets and clip moments --------------------------------------
#
# p_keep = sigmoid(A * s + B), s = (1 - blend) * z(logit of the ridge-logistic TasteModel above)
#                                   + blend * z(mean top-k cos to the keeps - mean top-k cos to the rejects)
# z() standardises with the out-of-fold (OOF) mean / sd, A and B are a Platt fit on the OOF scores, so
# p_keep is a calibrated probability for library candidates. Labels: the user's manual keeps (+1) and
# manual rejects (0) only; pending / unkept / auto decisions are never labels. Everything is seeded numpy
# (same embeddings + labels = same model). Thresholds come from the OOF predictions: `hide_below` (pending
# items under it are hidden from official sheets, never deleted; at most `max_false_hide` of the keeps
# would have been hidden) and `auto_keep_above` (precision >= `auto_keep_precision` on >=
# `auto_keep_min_items` items; only USED when `taste.auto_keep: true`, default false). Config: `taste:` in
# config/scoring.yaml.

SCORER_NAME = "taste_scorer.npz"


@dataclass
class ScorerConfig:
    enabled: bool = True
    l2: float = 10.0
    knn_k: int = 10
    blend: float = 0.5
    folds: int = 5
    seed: int = 33
    max_false_hide: float = 0.02
    hide_below: float | None = None  # None = the learned threshold
    auto_keep: bool = False
    auto_keep_above: float | None = None  # None = the learned threshold
    auto_keep_precision: float = 0.95
    auto_keep_min_items: int = 10
    clip_knn_k: int = 3
    clip_blend: float = 0.5
    hide_min_theme_keeps: int = (
        10  # no hiding for a theme with fewer own manual keeps (cold start: a new niche)
    )

    @classmethod
    def from_scoring(cls, cfg: dict | None) -> ScorerConfig:
        t = dict((cfg or {}).get("taste") or {})
        out = cls()
        for k in out.__dataclass_fields__:
            if k not in t:
                continue
            v = t[k]
            if k in ("hide_below", "auto_keep_above") and (v is None or str(v).lower() == "auto"):
                setattr(out, k, None)
            elif k in ("enabled", "auto_keep"):
                setattr(out, k, bool(v))
            elif k in ("knn_k", "folds", "seed", "auto_keep_min_items", "clip_knn_k", "hide_min_theme_keeps"):
                setattr(out, k, int(v))
            else:
                setattr(out, k, float(v))
        return out


def _unit(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64)
    if X.ndim != 2 or not len(X):
        return X.reshape(len(X), -1) if X.ndim == 2 else X
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n > 0, n, 1.0)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def topk_mean(sims: np.ndarray, k: int) -> np.ndarray:
    if sims.shape[1] == 0:
        return np.zeros(len(sims))
    k = max(1, min(int(k), sims.shape[1]))
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)


def knn_diff(X: np.ndarray, keep: np.ndarray, rej: np.ndarray, k: int) -> np.ndarray:
    """mean top-k cosine to the keeps minus mean top-k cosine to the rejects (0 for an empty side)."""
    X = _unit(X)
    a = topk_mean(X @ _unit(keep).T, k) if len(keep) else np.zeros(len(X))
    b = topk_mean(X @ _unit(rej).T, k) if len(rej) else np.zeros(len(X))
    return a - b


def stratified_folds(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold number per row, each class spread evenly over k folds (seeded permutation)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), int)
    for cls in (0, 1):
        idx = rng.permutation(np.where(y == cls)[0])
        folds[idx] = np.arange(len(idx)) % max(1, k)
    return folds


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    """ROC AUC (Mann-Whitney, ties averaged); None without both classes."""
    s, y = np.asarray(scores, np.float64), np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def platt(s: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """1-D logistic calibration p = sigmoid(a*s + b) by Newton (tiny ridge for stability)."""
    s, y = np.asarray(s, np.float64), np.asarray(y, np.float64)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = sigmoid(a * s + b)
        w = p * (1 - p) + 1e-9
        g = np.array([((y - p) * s).sum() - 1e-3 * a, (y - p).sum()])
        H = np.array([[(w * s * s).sum() + 1e-3, (w * s).sum()], [(w * s).sum(), w.sum()]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-9:
            break
    return float(a), float(b)


@dataclass
class _Raw:
    lr: np.ndarray  # logit of the logistic model
    nn: np.ndarray  # knn_diff


def _raw(model: TasteModel, keep: np.ndarray, rej: np.ndarray, X: np.ndarray, k: int) -> _Raw:
    return _Raw(logit(model.prob(X)), knn_diff(X, keep, rej, k))


def oof_raw(X: np.ndarray, y: np.ndarray, cfg: ScorerConfig, folds: np.ndarray) -> _Raw:
    """Out-of-fold raw scores: each row scored by a model that never saw it."""
    lr, nn = np.zeros(len(y)), np.zeros(len(y))
    for f in sorted(set(folds.tolist())):
        tr, te = folds != f, folds == f
        if len(set(y[tr].tolist())) < 2 or not te.any():
            continue
        m = TasteModel.fit(X[tr], y[tr], l2=cfg.l2)
        r = _raw(m, X[tr][y[tr] == 1], X[tr][y[tr] == 0], X[te], cfg.knn_k)
        lr[te], nn[te] = r.lr, r.nn
    return _Raw(lr, nn)


def choose_hide(p: np.ndarray, y: np.ndarray, max_false_hide: float) -> dict:
    """Highest threshold t (items with p < t hidden) that hides at most max_false_hide of the keeps."""
    p, y = np.asarray(p, np.float64), np.asarray(y)
    kp = np.sort(p[y == 1])
    if not len(kp):
        return {"threshold": 0.0, "false_hide_rate": 0.0, "keeps_hidden": 0, "rejects_hidden": 0}
    allowed = int(np.floor(max_false_hide * len(kp)))
    t = float(np.floor(kp[min(allowed, len(kp) - 1)] * 1000) / 1000)  # rounded down: never hides more
    return {"threshold": t, **hide_stats(p, y, t)}


def hide_stats(p: np.ndarray, y: np.ndarray, t: float) -> dict:
    p, y = np.asarray(p, np.float64), np.asarray(y)
    hid = p < t
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    kh, rh = int((hid & (y == 1)).sum()), int((hid & (y == 0)).sum())
    return {
        "false_hide_rate": round(kh / n1, 4) if n1 else 0.0,
        "keeps_hidden": kh,
        "rejects_hidden": rh,
        "reject_hide_rate": round(rh / n0, 4) if n0 else 0.0,
        "keeps_total": n1,
        "rejects_total": n0,
        "visible_keep_recall": round(1 - kh / n1, 4) if n1 else 1.0,
    }


def choose_auto_keep(p: np.ndarray, y: np.ndarray, precision: float, min_items: int) -> dict:
    """Lowest threshold t whose items (p >= t) reach `precision` with at least `min_items`; else None."""
    p, y = np.asarray(p, np.float64), np.asarray(y)
    order = np.argsort(-p, kind="mergesort")
    best: dict = {"threshold": None}
    tp = 0
    for n, i in enumerate(order, 1):
        tp += int(y[i] == 1)
        if n < len(order) and p[order[n]] == p[i]:
            continue  # take ties together
        if n >= min_items and tp / n >= precision:
            best = {"threshold": float(np.ceil(p[i] * 1000) / 1000)}
    if best["threshold"] is not None:
        best.update(auto_keep_stats(p, y, best["threshold"]))
    return best


def auto_keep_stats(p: np.ndarray, y: np.ndarray, t: float) -> dict:
    p, y = np.asarray(p, np.float64), np.asarray(y)
    sel = p >= t
    n, tp = int(sel.sum()), int((sel & (y == 1)).sum())
    n1 = int((y == 1).sum())
    return {
        "items": n,
        "true_keeps": tp,
        "precision": round(tp / n, 4) if n else None,
        "keep_recall": round(tp / n1, 4) if n1 else None,
    }


@dataclass
class TasteScorer:
    lr: TasteModel
    keep_emb: np.ndarray
    rej_emb: np.ndarray
    k: int
    blend: float
    stats: np.ndarray  # [lr_mu, lr_sd, nn_mu, nn_sd] from the OOF raw scores
    a: float
    b: float
    hide_below: float
    auto_keep_above: float | None
    meta: dict

    def combine(self, r: _Raw) -> np.ndarray:
        mu1, sd1, mu2, sd2 = (float(x) for x in self.stats)
        return (1 - self.blend) * (r.lr - mu1) / (sd1 or 1.0) + self.blend * (r.nn - mu2) / (sd2 or 1.0)

    def prob(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float64)
        if not len(X):
            return np.zeros(0)
        return sigmoid(self.a * self.combine(_raw(self.lr, self.keep_emb, self.rej_emb, X, self.k)) + self.b)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            w=self.lr.w, b=self.lr.b, mu=self.lr.mu, n_pos=self.lr.n_pos, n_neg=self.lr.n_neg,
            keep_emb=self.keep_emb.astype(np.float32), rej_emb=self.rej_emb.astype(np.float32),
            k=self.k, blend=self.blend, stats=self.stats, pa=self.a, pb=self.b,
        )  # fmt: skip
        meta = {**self.meta, "hide_below": self.hide_below, "auto_keep_above": self.auto_keep_above}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, path: Path) -> TasteScorer | None:
        path = Path(path)
        if not path.is_file():
            return None
        z = np.load(path, allow_pickle=False)
        meta = (
            json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").is_file() else {}
        )
        lr = TasteModel(z["w"], float(z["b"]), z["mu"], int(z["n_pos"]), int(z["n_neg"]))
        ak = meta.get("auto_keep_above")
        return cls(
            lr, z["keep_emb"], z["rej_emb"], int(z["k"]), float(z["blend"]), z["stats"], float(z["pa"]),
            float(z["pb"]), float(meta.get("hide_below", 0.0)), None if ak is None else float(ak), meta,
        )  # fmt: skip

    def thresholds(self, cfg: ScorerConfig) -> tuple[float, float | None]:
        """(hide_below, auto_keep_above) in force: config numbers win over the learned ones."""
        hide = self.hide_below if cfg.hide_below is None else cfg.hide_below
        ak = self.auto_keep_above if cfg.auto_keep_above is None else cfg.auto_keep_above
        return float(hide), ak


def fit_scorer(X: np.ndarray, y: np.ndarray, cfg: ScorerConfig, meta: dict | None = None) -> TasteScorer:
    """Full model on every label; standardisation, Platt and thresholds from the k-fold OOF scores."""
    X, y = _unit(X), np.asarray(y).astype(int)
    folds = stratified_folds(y, cfg.folds, cfg.seed)
    r = oof_raw(X, y, cfg, folds)
    stats = np.array([r.lr.mean(), r.lr.std() or 1.0, r.nn.mean(), r.nn.std() or 1.0])
    tmp = TasteScorer(TasteModel.fit(X, y, l2=cfg.l2), X[y == 1], X[y == 0], cfg.knn_k, cfg.blend, stats,
                      1.0, 0.0, 0.0, None, {})  # fmt: skip
    s_oof = tmp.combine(r)
    tmp.a, tmp.b = platt(s_oof, y)
    p_oof = sigmoid(tmp.a * s_oof + tmp.b)
    hide = choose_hide(p_oof, y, cfg.max_false_hide)
    ak = choose_auto_keep(p_oof, y, cfg.auto_keep_precision, cfg.auto_keep_min_items)
    tmp.hide_below, tmp.auto_keep_above = hide["threshold"], ak["threshold"]
    tmp.meta = {
        **(meta or {}),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "config": asdict(cfg),
        "oof": {"auc": auc(p_oof, y), "hide": hide, "auto_keep": ak},
        "_p_oof": p_oof,
    }
    return tmp


def evaluate(X: np.ndarray, y: np.ndarray, groups: list[str], cfg: ScorerConfig) -> dict:
    """Held-out metrics: k-fold OOF (every label scored by a model that never saw it), an 80/20 check
    (thresholds chosen on the 80 % only, measured on the untouched 20 %), and leave-one-theme-out AUC."""
    X, y = _unit(X), np.asarray(y).astype(int)
    full = fit_scorer(X, y, cfg)
    p_oof = full.meta.pop("_p_oof")
    r = oof_raw(X, y, cfg, stratified_folds(y, cfg.folds, cfg.seed))
    out: dict = {
        "labels": {"pos": int(y.sum()), "neg": int(len(y) - y.sum())},
        "split": f"{cfg.folds}-fold stratified, seed {cfg.seed}",
        "oof_auc": auc(p_oof, y),
        "oof_auc_logistic_only": auc(r.lr, y),
        "oof_auc_knn_only": auc(r.nn, y),
        "hide": full.meta["oof"]["hide"],
        "auto_keep": full.meta["oof"]["auto_keep"],
        "auto_keep_curve": {
            f"{t:.2f}": auto_keep_stats(p_oof, y, t) for t in (0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
        },
    }
    g = np.asarray(groups)
    out["within_theme_auc"] = {
        t: {
            "auc": auc(p_oof[g == t], y[g == t]),
            "pos": int(y[g == t].sum()),
            "neg": int((1 - y[g == t]).sum()),
        }
        for t in sorted(set(groups))
    }
    folds = stratified_folds(y, cfg.folds, cfg.seed)
    test = folds == 0
    if test.any() and len(set(y[~test].tolist())) == 2:
        inner = fit_scorer(X[~test], y[~test], cfg)
        inner.meta.pop("_p_oof", None)
        pt = inner.prob(X[test])
        out["holdout_20"] = {
            "train": int((~test).sum()),
            "test": int(test.sum()),
            "auc": auc(pt, y[test]),
            "hide_below": inner.hide_below,
            "hide": hide_stats(pt, y[test], inner.hide_below),
            "auto_keep_above": inner.auto_keep_above,
            "auto_keep": None
            if inner.auto_keep_above is None
            else auto_keep_stats(pt, y[test], inner.auto_keep_above),
        }
    loto: dict[str, dict] = {}
    for theme in sorted(set(groups)):
        te = g == theme
        if te.sum() < 10 or len(set(y[te].tolist())) < 2 or len(set(y[~te].tolist())) < 2:
            continue
        m = TasteModel.fit(X[~te], y[~te], l2=cfg.l2)
        rr = _raw(m, X[~te][y[~te] == 1], X[~te][y[~te] == 0], X[te], cfg.knn_k)
        loto[theme] = {
            "auc": auc(full.combine(rr), y[te]),
            "pos": int(y[te].sum()),
            "neg": int((1 - y[te]).sum()),
        }
    out["leave_one_theme_out"] = loto
    return out


# -- clip moments (positives only: the user's approved clips; unreviewed moments are NOT negatives) ----------


def clip_scores(
    scorer: TasteScorer,
    emb: dict[int, np.ndarray],
    kept: list[int],
    cfg: ScorerConfig,
) -> dict[int, dict]:
    """Per moment: p_img (image scorer on the mean thumbnail embedding), sim_keep (mean top-k cosine to the
    approved clips, itself excluded) and p_keep = (1-clip_blend)*p_img + clip_blend*sigmoid(z(sim_keep)),
    z = standardised over all scored moments. A relative "most like your keeps" score, not a calibrated
    probability (there are no clip negatives)."""
    ns = sorted(emb)
    if not ns:
        return {}
    E = _unit(np.stack([emb[n] for n in ns]))
    p_img = scorer.prob(E)
    kidx = [i for i, n in enumerate(ns) if n in set(kept)]
    if kidx:
        S = E @ E[kidx].T
        for col, i in enumerate(kidx):
            S[i, col] = -1.0  # never your own neighbour (cosine floor)
        k = max(1, min(cfg.clip_knn_k, len(kidx) - 1 if len(kidx) > 1 else 1))
        sim = topk_mean(S, k)
    else:
        sim = np.zeros(len(ns))
    sd = float(sim.std()) or 1.0
    p_sim = sigmoid((sim - float(sim.mean())) / sd)
    p = (1 - cfg.clip_blend) * p_img + cfg.clip_blend * p_sim
    return {
        n: {
            "p_keep": round(float(p[i]), 4),
            "p_img": round(float(p_img[i]), 4),
            "sim_keep": round(float(sim[i]), 4),
        }
        for i, n in enumerate(ns)
    }


def clip_holdout(
    scorer: TasteScorer,
    emb: dict[int, np.ndarray],
    kept: list[int],
    unreviewed: list[int],
    cfg: ScorerConfig,
    frac: float = 0.2,
) -> dict:
    """Positive-unlabelled check: hide a seeded `frac` of the approved clips, score with the rest, and measure
    how high the hidden keeps rank among the unreviewed moments (AUC keeps vs unreviewed; a lower bound of the
    true AUC, since some unreviewed moments would be keeps)."""
    kept = [n for n in sorted(kept) if n in emb]
    unrev = [n for n in sorted(unreviewed) if n in emb]
    if len(kept) < 5 or not unrev:
        return {"skipped": "fewer than 5 approved clips with an embedding"}
    rng = np.random.default_rng(cfg.seed)
    held = sorted(int(x) for x in rng.choice(kept, size=max(1, int(round(frac * len(kept)))), replace=False))
    train = [n for n in kept if n not in set(held)]
    sub = {n: emb[n] for n in held + train + unrev}
    sc = clip_scores(scorer, sub, train, cfg)
    ev = held + unrev
    y = np.array([1] * len(held) + [0] * len(unrev))
    out: dict[str, Any] = {"held_out_keeps": len(held), "unreviewed": len(unrev), "train_keeps": len(train)}
    for key in ("p_keep", "p_img", "sim_keep"):
        s = np.array([sc[n][key] for n in ev])
        rank = [(s[len(held) :] > s[i]).sum() / len(unrev) for i in range(len(held))]
        out[key] = {"auc_vs_unreviewed": auc(s, y), "median_top_pct": round(float(np.median(rank)) * 100, 1)}
    return out
