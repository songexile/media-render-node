"""Bandit (MC-27 part 2): which niche x format to make / post next, plus a small separate bandit for the look.

Arms = (niche, format) for every UNPAUSED niche with enough approved clips (config/bandit.yaml `min_clips`)
and every format that niche can actually make (formats.feasible; e.g. longshot needs a long clip). The look
(none | valencia_xpro) is a second, independent Beta bandit: simple and explainable, no factored model.

Reward per post (0..1, see config/bandit.yaml): retention = avg watch / reel length (capped at 1; fallback avg
watch / 15 s when the length is unknown), plus a small share+save-per-view term. Observations come from
out/posting/posts.json (the newest snapshot of each post, api or manual) and are weighted by
0.5 ** (age_days / half_life_days). Posterior per arm: Beta(alpha0 + sum w r, beta0 + sum w (1 - r)).

Picking (`pick`): while fewer than `cold_start_posts` posts have a reward, a forced round-robin (the
least-tried format, then the least-tried niche, then the least-tried arm;
posts + already-queued reels both count as tried). After that:
with probability `epsilon` a random arm, else Thompson sampling (one Beta draw per arm, highest wins).
In one batch an arm is used once and a format repeats only when no other format is left,
so the queue stays mixed.
Deterministic for a given seed. Song id is recorded on every post but arms are not per song.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import stats as ST

CONFIG_NAME = "bandit.yaml"
DEFAULTS: dict[str, Any] = {
    "half_life_days": 17.0,
    "cold_start_posts": 16,
    "epsilon": 0.1,
    "prior": {"alpha": 1.0, "beta": 1.0},
    "reward": {
        "retention_weight": 0.85,
        "share_save_weight": 0.15,
        "share_save_full_rate": 0.05,
        "watch_fallback_seconds": 15.0,
    },
    "formats": ["cuts", "loop", "longshot", "build", "split"],
    "looks": ["none", "valencia_xpro"],
    "min_clips": 8,
    "seed": 27,
}

Arm = tuple[str, str]  # (niche, format)


def load_config(config_dir: Path) -> dict[str, Any]:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    p = Path(config_dir) / CONFIG_NAME
    if p.is_file():
        raw = yaml.safe_load(p.read_text()) or {}
        for k, v in raw.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
    return cfg


@dataclass
class Obs:
    niche: str
    format: str
    look: str
    reward: float
    at: _dt.datetime
    song_id: str = ""
    post: str = ""


def reward(metrics: Mapping[str, Any], duration: float | None, cfg: Mapping[str, Any]) -> float | None:
    """0..1 from a post's metrics, or None when there is no watch time (nothing is guessed)."""
    rc = cfg["reward"]
    watch = metrics.get("avg_watch_s")
    if watch is None:
        return None
    base = float(duration) if duration else float(rc["watch_fallback_seconds"])
    r_ret = max(0.0, min(1.0, float(watch) / base)) if base > 0 else 0.0
    views = metrics.get("views")
    if views:
        ss = float(metrics.get("shares") or 0) + float(metrics.get("saved") or 0)
        r_sec = max(0.0, min(1.0, (ss / float(views)) / float(rc["share_save_full_rate"])))
        w1, w2 = float(rc["retention_weight"]), float(rc["share_save_weight"])
        return round((w1 * r_ret + w2 * r_sec) / (w1 + w2), 4)
    return round(r_ret, 4)


def _time(s: Any) -> _dt.datetime | None:
    if not s:
        return None
    try:
        t = _dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=_dt.UTC)


def observations(out_dir: Path, cfg: Mapping[str, Any]) -> list[Obs]:
    """One observation per post that has a watch time (newest values over all its snapshots)."""
    out = []
    for key, rec in ST.load_posts(out_dir)["posts"].items():
        m = ST.latest_metrics(rec)
        r = reward(m, rec.get("duration"), cfg)
        if r is None or not rec.get("niche"):
            continue
        at = _time(rec.get("posted_at")) or _time((rec.get("snapshots") or [{}])[-1].get("at"))
        if at is None:
            continue
        out.append(
            Obs(
                rec["niche"],
                rec.get("format") or "cuts",
                rec.get("look") or "none",
                r,
                at,
                rec.get("song_id", ""),
                key,
            )
        )
    return out


def decay(age_days: float, half_life: float) -> float:
    return 0.5 ** (max(0.0, age_days) / half_life) if half_life > 0 else 1.0


@dataclass
class Post:
    alpha: float
    beta: float
    n_weighted: float = 0.0
    n: int = 0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


def posteriors(
    obs: Iterable[Obs], keys: Sequence[Any], key_of, cfg: Mapping[str, Any], now: _dt.datetime
) -> dict[Any, Post]:
    a0, b0 = float(cfg["prior"]["alpha"]), float(cfg["prior"]["beta"])
    out = {k: Post(a0, b0) for k in keys}
    for o in obs:
        k = key_of(o)
        if k not in out:
            continue
        w = decay((now - o.at).total_seconds() / 86400.0, float(cfg["half_life_days"]))
        p = out[k]
        p.alpha += w * o.reward
        p.beta += w * (1.0 - o.reward)
        p.n_weighted += w
        p.n += 1
    return out


@dataclass
class Choice:
    niche: str
    format: str
    look: str
    why: str
    score: float | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Bandit:
    arms: list[Arm]
    cfg: dict[str, Any]
    obs: list[Obs] = field(default_factory=list)
    now: _dt.datetime = field(default_factory=lambda: _dt.datetime.now(_dt.UTC))
    tried: Mapping[Arm, int] = field(default_factory=dict)  # already queued / posted, for round robin

    @property
    def cold(self) -> bool:
        return len(self.obs) < int(self.cfg["cold_start_posts"])

    def post(self) -> dict[Arm, Post]:
        return posteriors(self.obs, self.arms, lambda o: (o.niche, o.format), self.cfg, self.now)

    def look_post(self) -> dict[str, Post]:
        return posteriors(self.obs, list(self.cfg["looks"]), lambda o: o.look, self.cfg, self.now)

    def _counts(self) -> dict[Arm, int]:
        c = {a: int(self.tried.get(a, 0)) for a in self.arms}
        for o in self.obs:
            if (o.niche, o.format) in c:
                c[(o.niche, o.format)] += 1
        return c

    def pick(self, n: int, seed: int | None = None, avoid_formats: Iterable[str] = ()) -> list[Choice]:
        """n distinct arms (see module doc); `avoid_formats` = formats already waiting in the queue (used
        last, so the queue stays mixed)."""
        if not self.arms:
            return []
        rng = np.random.default_rng([int(self.cfg["seed"] if seed is None else seed), len(self.obs), n])
        post = self.post()
        counts = self._counts()
        fmt_used: dict[str, int] = {}
        for f in avoid_formats:
            fmt_used[f] = fmt_used.get(f, 0) + 1
        niche_used: dict[str, int] = {}
        for (nn, f), c in counts.items():
            fmt_used[f] = fmt_used.get(f, 0) + c
            niche_used[nn] = niche_used.get(nn, 0) + c
        chosen: list[Choice] = []
        left = list(self.arms)
        batch_fmts: set[str] = set(avoid_formats)
        for _ in range(min(n, len(left))):
            fresh = [a for a in left if a[1] not in batch_fmts] or left
            if self.cold:
                r = rng.random(len(fresh))
                order = sorted(
                    range(len(fresh)),
                    key=lambda i: (
                        fmt_used.get(fresh[i][1], 0),
                        niche_used.get(fresh[i][0], 0),
                        counts[fresh[i]],
                        r[i],
                    ),
                )
                arm = fresh[order[0]]
                why = (
                    f"cold start ({len(self.obs)}/{self.cfg['cold_start_posts']} posts with a reward): "
                    f"least-tried format/arm (tried {counts[arm]}x)"
                )
                score = None
            elif rng.random() < float(self.cfg["epsilon"]):
                arm = fresh[int(rng.integers(len(fresh)))]
                why, score = f"exploration (epsilon {self.cfg['epsilon']})", None
            else:
                draws = [float(rng.beta(post[a].alpha, post[a].beta)) for a in fresh]
                i = int(np.argmax(draws))
                arm, score = fresh[i], draws[i]
                p = post[arm]
                why = (
                    f"Thompson draw {score:.3f} (posterior mean {p.mean:.3f}, {p.n} posts, "
                    f"weight {p.n_weighted:.1f})"
                )
            left.remove(arm)
            batch_fmts.add(arm[1])
            fmt_used[arm[1]] = fmt_used.get(arm[1], 0) + 1
            niche_used[arm[0]] = niche_used.get(arm[0], 0) + 1
            counts[arm] += 1
            chosen.append(Choice(arm[0], arm[1], self.pick_look(rng), why, score))
        return chosen

    def pick_look(self, rng: np.random.Generator) -> str:
        looks = list(self.cfg["looks"])
        if self.cold or rng.random() < float(self.cfg["epsilon"]):
            return looks[int(rng.integers(len(looks)))]
        lp = self.look_post()
        return looks[int(np.argmax([rng.beta(lp[k].alpha, lp[k].beta) for k in looks]))]

    def report(self) -> dict[str, Any]:
        post = self.post()
        lp = self.look_post()
        rows: list[dict[str, Any]] = sorted(
            (
                {
                    "niche": a[0],
                    "format": a[1],
                    "mean": round(p.mean, 4),
                    "alpha": round(p.alpha, 3),
                    "beta": round(p.beta, 3),
                    "posts": p.n,
                    "weight": round(p.n_weighted, 3),
                }
                for a, p in post.items()
            ),
            key=lambda r: (-float(r["mean"]), str(r["niche"]), str(r["format"])),
        )
        return {
            "arms": rows,
            "looks": {k: {"mean": round(p.mean, 4), "posts": p.n} for k, p in lp.items()},
            "observations": len(self.obs),
            "cold_start": self.cold,
            "cold_start_posts": self.cfg["cold_start_posts"],
            "half_life_days": self.cfg["half_life_days"],
            "epsilon": self.cfg["epsilon"],
        }


def available_arms(
    fo, analysis, config_dir: Path, cfg: Mapping[str, Any], song: Path | None = None
) -> tuple[list[Arm], list[str], list[str]]:
    """(arms, niches, notes): unpaused niches with >= min_clips approved clips (paused footage excluded) x the
    formats each can make. Paused niches never appear."""
    from . import formats as F
    from . import niches as NI

    paused = NI.load(Path(config_dir))
    pv = sorted(paused.vibes)
    notes: list[str] = []
    niches = []
    for v in fo.vocab:
        if v in paused.vibes or paused.any_part(v):
            continue
        n = len(F.footage_for(fo, v, pv))
        if n >= int(cfg["min_clips"]):
            niches.append(v)
        elif n:
            notes.append(f"{v}: {n} approved clips (< min_clips {cfg['min_clips']}), not an arm yet")
    arms: list[Arm] = []
    for v in niches:
        for f in cfg["formats"]:
            ok, why = F.feasible(f, fo, v, analysis, pv)
            if ok:
                arms.append((v, f))
            else:
                notes.append(why)
    return arms, niches, notes


def format_report(rep: Mapping[str, Any], picks: Sequence[Choice] = ()) -> str:
    lines = [
        f"bandit: {rep['observations']} post(s) with a reward; "
        + (
            f"COLD START (round-robin until {rep['cold_start_posts']})"
            if rep["cold_start"]
            else "Thompson sampling"
        )
        + f"; half-life {rep['half_life_days']} d, epsilon {rep['epsilon']}",
        "arm (niche x format)          mean   posts  weight",
    ]
    for r in rep["arms"]:
        lines.append(
            f"  {r['niche'] + ' x ' + r['format']:<28} {r['mean']:.3f}  {r['posts']:>5}  {r['weight']:.2f}"
        )
    lines.append(
        "looks: " + ", ".join(f"{k} {v['mean']:.3f} ({v['posts']})" for k, v in rep["looks"].items())
    )
    if picks:
        lines.append("next picks:")
        lines += [f"  {i}. {c.niche} x {c.format} (look {c.look}): {c.why}" for i, c in enumerate(picks, 1)]
    return "\n".join(lines)
