"""Query discovery: propose NEW search phrases without spending any searches.

Sources (all offline): (a) words, domains, camera filename prefixes and usernames mined from the
user's KEPT images; (b) theme templates from config/queries.yaml (era operators + amateur signals).
Candidates are ranked by the hit rate (kept/shown) of the query that produced their source image,
and anything already searched / already listed / near-identical is dropped. Nothing here touches
media/queries.txt: proposals go to media/queries_suggested.txt for the user to approve.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from .queries import QueryStats, generate

DEFAULTS = {
    "stopwords": [
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "photo",
        "photos",
        "picture",
        "pictures",
        "image",
        "images",
        "page",
        "home",
        "index",
        "blog",
        "gallery",
        "album",
        "pics",
        "jpg",
        "jpeg",
        "http",
        "https",
        "www",
        "com",
        "html",
        "view",
        "free",
        "online",
        "best",
        "advertising",
        # site-title boilerplate (multilingual)
        "welcome",
        "contact",
        "about",
        "news",
        "info",
        "impressum",
        "login",
        "search",
        "shop",
        "tour",
        "tours",
        "touren",
        "tourist",
        "trip",
        "trips",
        "reise",
        "reisen",
        "reiseführer",
        "ausflüge",
        "ausflug",
        "stadtführungen",
        "stadtführung",
        "führung",
        "klasse",
        "deutsch",
        "deutsche",
        "und",
        "der",
        "die",
        "das",
        "von",
        "mit",
        "für",
        "viaje",
        "viajes",
        "voyage",
        "voyages",
        "visite",
        "visites",
        "excursion",
        "excursions",
        "hotel",
        "hotels",
        "hostel",
        "booking",
        "reviews",
        "review",
        "guide",
        "guides",
        "agency",
        "travel",
        "city",
        "your",
        "private",
        "small",
        "group",
        "package",
        "packages",
    ],  # fmt: skip
    # generic nouns: a query that is just ONE content word + these is dropped as nonsense
    "generic_nouns": [
        "photo",
        "photos",
        "picture",
        "pictures",
        "image",
        "images",
        "pics",
        "pic",
        "gallery",
        "album",
        "page",
        "home",
        "blog",
        "site",
        "web",
        "website",
        "tour",
        "tours",
        "guide",
        "info",
        "news",
        "travel",
        "trip",
        "holiday",
        "vacation",
        "city",
        "town",
        "street",
    ],  # fmt: skip
    # domains containing these are tour operators / booking sites, not amateur sources
    "skip_domain_words": ["tour", "touren", "reisen", "travel", "hotel", "booking", "viaje", "voyage"],
    # mined title terms must be places (or camera/filename signals), not arbitrary words
    "known_places": [
        "bangkok",
        "sukhumvit",
        "khao san",
        "silom",
        "chiang mai",
        "chiang rai",
        "phuket",
        "koh samui",
        "koh phangan",
        "krabi",
        "pattaya",
        "ayutthaya",
        "hanoi",
        "saigon",
        "ho chi minh",
        "hoi an",
        "da nang",
        "nha trang",
        "dalat",
        "sapa",
        "phnom penh",
        "siem reap",
        "sihanoukville",
        "vientiane",
        "luang prabang",
        "vang vieng",
        "yangon",
        "mandalay",
        "bagan",
        "kuala lumpur",
        "penang",
        "georgetown",
        "malacca",
        "singapore",
        "jakarta",
        "yogyakarta",
        "ubud",
        "kuta",
        "seminyak",
        "bali",
        "lombok",
        "manila",
        "cebu",
        "hong kong",
        "kowloon",
        "macau",
        "shenzhen",
        "guangzhou",
        "shanghai",
        "beijing",
        "taipei",
        "seoul",
        "busan",
        "tokyo",
        "osaka",
        "kyoto",
        "shibuya",
        "akihabara",
        "nagoya",
        "kathmandu",
        "delhi",
        "goa",
        "mumbai",
        "colombo",
        "auckland",
        "wellington",
        "christchurch",
        "sydney",
        "melbourne",
        "brisbane",
        "perth",
        "moscow",
        "saint petersburg",
        "novosibirsk",
        "omsk",
        "irkutsk",
        "tomsk",
        "krasnoyarsk",
        "yekaterinburg",
        "vladivostok",
        "norilsk",
        "kiev",
        "kharkov",
        "minsk",
        "almaty",
        "astana",
        "ulaanbaatar",
        "murmansk",
        "perm",
        "tyumen",
    ],  # fmt: skip
    # themes with fewer manual keeps than this get seed queries built from themes.yaml keywords
    "seed_min_keeps": 8,
    "seed_signals": [
        "DSC0",
        "IMG_",
        "PICT",
        "flickr",
        "photobucket",
        "forum",
        "blogspot",
        "site:blogspot.com",
        "site:photobucket.com",
        "site:flickr.com",
        "my photos",
        "holiday pics",
    ],  # fmt: skip
    "skip_domains": [
        "wikipedia.org",
        "wikimedia.org",
        "pinterest.com",
        "shutterstock.com",
        "alamy.com",
        "gettyimages.com",
        "istockphoto.com",
        "dreamstime.com",
        "123rf.com",
        "unsplash.com",
        "pexels.com",
        "pixabay.com",
        "depositphotos.com",
        "tripadvisor.com",
        "booking.com",
    ],  # fmt: skip
    # exploration share (niches with no keeps behind them) and query_stats family factors
    "explore_share": 0.4,
    "dead_penalty": 0.3,
    "proven_boost": 0.5,
    "family_overlap": 0.5,  # content-word overlap (Jaccard) at/above which two queries are the same family
    "similarity": 0.75,  # token Jaccard at/above this = near-identical
    "min_token_len": 4,
}
FILE_RE = re.compile(r"^(DSCN|DSCF|DSC|IMG|CIMG|PICT|SAM|P|MVC|IM)[_-]?\d", re.I)
OP_RE = re.compile(r"^(before|after):\d{4}$", re.I)


def tokens(q: str) -> frozenset[str]:
    """Comparable token set: lowercase words, no era operators."""
    return frozenset(
        t for t in re.split(r"[^\w:.]+", q.lower().replace('"', " ")) if t and not OP_RE.match(t)
    )


def near_identical(a: frozenset[str], b: frozenset[str], threshold: float) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    jac = len(a & b) / len(a | b)
    return jac >= threshold or (a < b or b < a) and abs(len(a) - len(b)) <= 1


def content_words(q: str, cfg: dict) -> list[str]:
    """Query words that carry meaning (no era operators, site: filters, camera signals, stopwords)."""
    signals = {t for sig in cfg.get("seed_signals", []) for t in tokens(sig)}
    stop = {w.lower() for w in cfg["stopwords"]}
    return [
        w
        for w in tokens(q)
        if not w.startswith("site:") and w not in signals and w not in stop and not FILE_RE.match(w)
    ]


def is_generic(q: str, cfg: dict) -> bool:
    """True for queries that are just 'word + generic noun' (or only generic nouns / boilerplate)."""
    nouns = {w.lower() for w in cfg["generic_nouns"]}
    words = tokens(q)
    if any(w in nouns for w in words) and len(content_words(q, cfg)) <= 1:
        return True
    return not content_words(q, cfg) and not any(w.startswith("site:") for w in words)


@dataclass
class Suggestion:
    theme: str
    query: str
    score: float
    source: str  # domain | title | user | filename | template
    why: str
    parents: list[str] = field(default_factory=list)

    @property
    def explore(self) -> bool:
        return self.source == "explore"


def _family(a: set[str], b: set[str], overlap: float) -> bool:
    """Same family: content-word Jaccard >= overlap, or one is contained in the other (>= 2 words shared)."""
    if not a or not b:
        return False
    inter = len(a & b)
    return inter / len(a | b) >= overlap or (inter >= 2 and (a <= b or b <= a))


def family_factor(q: str, stats: QueryStats, cfg: dict) -> float:
    """Score factor for a proposal from what query_stats says about its family.

    Family of a dead (0 results) query -> dead_penalty (<1). Family of a proven query -> 1 + proven_boost x
    min(keeps per search, 5) / 5.
    """
    words = set(content_words(q, cfg))
    ov = float(cfg["family_overlap"])
    proven = 0.0
    is_dead = False
    for sq, r in stats.data.items():
        sw = set(content_words(sq, cfg))
        if not _family(words, sw, ov):
            continue
        if stats.is_dead(sq):
            is_dead = True
        elif r.get("kept", 0) > 0:
            proven = max(proven, stats.keeps_per_search(sq))
    if proven > 0:
        return 1.0 + float(cfg["proven_boost"]) * min(proven, 5.0) / 5.0
    return float(cfg["dead_penalty"]) if is_dead else 1.0


def explore_queries(
    theme: str, tcfg: dict, templates: dict, stats: QueryStats, cfg: dict, eras: list[str], seed: int = 0
) -> list[str]:
    """New-niche queries for a theme: its `explore:` niches (queries.yaml / themes.yaml) x signal x era.

    Anything in the family of a query that already produced keeps is dropped (that is exploitation, not
    exploration), as is anything in the family of a query that returned nothing.
    """
    tpl = templates.get("themes", {}).get(theme, {})
    niches = [str(x) for x in tpl.get("explore", [])] + [str(x) for x in tcfg.get("explore", [])]
    signals = [*templates.get("amateur_signals", []), *cfg["seed_signals"]]
    signals = [x for x in dict.fromkeys(signals) if x and not x.startswith("site:")] or [""]
    ov = float(cfg["family_overlap"])
    kept_w = [set(content_words(q, cfg)) for q, r in stats.data.items() if r.get("kept", 0) > 0]
    dead_w = [set(content_words(q, cfg)) for q in stats.data if stats.is_dead(q)]
    out: list[str] = []
    for i, niche in enumerate(dict.fromkeys(niches)):
        w = set(content_words(niche, cfg))
        if any(_family(w, o, ov) for o in kept_w + dead_w) or any(len(w & o) >= 2 for o in kept_w):
            continue
        sig = signals[(i + seed) % len(signals)]
        out.append(" ".join(x for x in (niche, sig, eras[(i + seed) % len(eras)]) if x))
    return out


def _domain(url: str) -> str:
    host = urlparse(url or "").netloc.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def _vocab(templates: dict) -> set[str]:
    words: set[str] = set()
    for t in templates.get("themes", {}).values():
        for s in [*t.get("subjects", []), *t.get("places", [])]:
            words |= tokens(s)
    for a in templates.get("amateur_signals", []):
        words |= tokens(a)
    return words


def mine(images: dict[str, dict], templates: dict, cfg: dict) -> dict[str, dict[str, Counter]]:
    """Per theme: Counters of domains / title words / usernames / filename prefixes from kept images."""
    stop = {w.lower() for w in cfg["stopwords"]}
    skip = tuple(cfg["skip_domains"])
    vocab = _vocab(templates) | stop
    template_places = {
        p.lower() for tpl in templates.get("themes", {}).values() for p in tpl.get("places", [])
    }
    # new places only: ones the templates already cover are not "discoveries"
    places = sorted({p.lower() for p in cfg.get("known_places", [])} - template_places)
    out: dict[str, dict[str, Counter]] = {}
    for rec in images.values():
        if rec.get("synthetic") or rec.get("label_source") == "auto":
            continue
        src = rec.get("source") or {}
        if not src.get("query"):
            continue
        theme = (rec.get("tags") or ["unsorted"])[0]
        bag = out.setdefault(theme, {k: Counter() for k in ("domain", "title", "user", "filename")})
        qtok = tokens(src["query"])
        for url in (src.get("page_url", ""), src.get("url", "")):
            d = _domain(url)
            if d and not d.endswith(skip) and not any(w in d for w in cfg["skip_domain_words"]):
                bag["domain"][d] += 1
                break
        title = src.get("page_title", "").lower()
        for place in places:
            if place not in qtok and re.search(rf"(?<!\w){re.escape(place)}(?!\w)", title):
                bag["title"][place] += 1
        for w in qtok:  # leftover query words that are not template vocabulary = usernames / names
            if w not in vocab and not w.startswith("site:") and len(w) >= 4 and w.isalnum():
                bag["user"][w] += 1
        base = Path(urlparse(src.get("url", "")).path).name
        m = FILE_RE.match(base)
        if m:
            bag["filename"][m.group(1).upper()] += 1
    return out


def suggest(
    images: dict[str, dict],
    templates: dict,
    stats: QueryStats,
    existing: list[str],
    theme: str | None = None,
    n: int = 20,
    cfg: dict | None = None,
    seed: int = 0,
    fresh: dict[str, int] | None = None,
    theme_cfg: dict | None = None,
) -> list[Suggestion]:
    """Propose up to n queries. Every theme gets a quota (fewest fresh images = biggest share)."""
    cfg = {**DEFAULTS, **(templates.get("suggest") or {}), **(cfg or {})}
    eras = templates.get("era_operators") or ["before:2011"]
    thr = float(cfg["similarity"])
    mined = mine(images, templates, cfg)
    # hit rate of the query each kept image came from, per theme: the evidence behind a source
    parent_rate: dict[str, float] = {}
    for rec in images.values():
        q = (rec.get("source") or {}).get("query")
        if q and not rec.get("synthetic") and rec.get("label_source") != "auto":
            parent_rate[q] = stats.hit_rate(q)

    cands: list[Suggestion] = []

    def add(t: str, q: str, base: float, count: int, source: str, why: str) -> None:
        cands.append(Suggestion(t, q, base * (1 + 0.25 * math.log1p(count)), source, why))

    theme_names = [t for t in templates.get("themes", {}) if theme in (None, t)]
    avg_parent = sum(parent_rate.values()) / len(parent_rate) if parent_rate else 0.25
    for t in theme_names:
        tpl = templates["themes"][t]
        subs, places = tpl.get("subjects") or [""], tpl.get("places") or [""]
        bag = mined.get(t, {})
        k = 0

        def era() -> str:
            nonlocal k
            k += 1
            return eras[(k + seed) % len(eras)]

        for d, c in bag.get("domain", Counter()).most_common(6):
            add(t, f"site:{d} {places[k % len(places)]} {era()}".replace("  ", " "), avg_parent, c,
                "domain", f"{d} gave {c} kept image(s)")  # fmt: skip
        for w, c in bag.get("title", Counter()).most_common(8):
            add(t, f"{w} {subs[k % len(subs)]} {era()}", avg_parent * 0.8, c,
                "title", f"'{w}' in {c} kept page title(s)")  # fmt: skip
        for u, c in bag.get("user", Counter()).most_common(4):
            add(t, f"{u} {era()}", avg_parent * 1.1, c, "user", f"'{u}' (user/name) in kept queries")
            add(t, f"{u} photos {places[k % len(places)]} {era()}", avg_parent, c, "user",
                f"'{u}' + place")  # fmt: skip
        for f, c in bag.get("filename", Counter()).most_common(3):
            add(t, f"{f} {subs[k % len(subs)]} {places[k % len(places)]} {era()}", avg_parent * 0.9, c,
                "filename", f"camera filename prefix {f} on kept images")  # fmt: skip
    keeps: Counter = Counter()
    for rec in images.values():
        if not rec.get("synthetic") and rec.get("label_source") != "auto" and rec.get("tags"):
            keeps[rec["tags"][0]] += 1
    for t in theme_names:  # themes with few/no keeps: nothing to mine, so seed from themes.yaml keywords
        if keeps[t] < int(cfg["seed_min_keeps"]):
            for q in seed_queries(t, (theme_cfg or {}).get(t, {}), templates, cfg, eras, seed):
                cands.append(Suggestion(t, q, 0.6, "seed", f"seed from {t} keywords ({keeps[t]} keeps)"))
    for t, q in generate(templates, theme, n_per_theme=max(6, n // 2), seed=seed + 1):
        cands.append(Suggestion(t, q, 0.8 * stats.hit_rate(q), "template", "theme template + era operator"))

    for cand in cands:  # query_stats feedback: boost proven families, penalise families that returned nothing
        cand.score *= family_factor(cand.query, stats, cfg)
    n_explore = round(n * float(cfg["explore_share"])) if n >= 2 else 0
    if n_explore:
        for t in theme_names:
            for q in explore_queries(t, (theme_cfg or {}).get(t, {}), templates, stats, cfg, eras, seed):
                cands.append(Suggestion(t, q, 0.5, "explore", "new niche, no keeps behind it yet"))

    seen = [tokens(q) for q in existing]
    seen += [tokens(q) for q, r in stats.data.items() if r.get("searches", 0) > 0 or r.get("shown", 0) > 0]
    by_theme: dict[str, dict[str, list[Suggestion]]] = {}
    for cand in sorted(cands, key=lambda s: -s.score):
        if is_generic(cand.query, cfg):
            continue
        tk = tokens(cand.query)
        if any(near_identical(tk, s, thr) for s in seen):
            continue
        seen.append(tk)  # also drops near-duplicates among the proposals themselves
        by_theme.setdefault(cand.theme, {}).setdefault(cand.source, []).append(cand)
    exploit = {t: {k: v for k, v in srcs.items() if k != "explore"} for t, srcs in by_theme.items()}
    explore = {t: {"explore": srcs["explore"]} for t, srcs in by_theme.items() if "explore" in srcs}
    picked = _pick(explore, n_explore, None)  # exploration spreads evenly over themes, not by need
    picked += _pick(exploit, n - len(picked), fresh, guarantee=True)  # a short explore pool frees budget
    return sorted(picked, key=lambda s: -s.score)


def _pick(
    by_theme: dict[str, dict[str, list[Suggestion]]],
    n: int,
    fresh: dict[str, int] | None,
    guarantee: bool = False,
) -> list[Suggestion]:
    """Per-theme quota (fewest fresh images = biggest share), best-first round-robin across sources."""
    by_theme = {t: {k: list(v) for k, v in srcs.items() if v} for t, srcs in by_theme.items()}
    by_theme = {t: srcs for t, srcs in by_theme.items() if srcs}
    if n <= 0 or not by_theme:
        return []
    fr = {t: (fresh or {}).get(t, 0) for t in by_theme}
    avail = {t: sum(len(v) for v in by_theme[t].values()) for t in by_theme}
    quota = plan_budget(n, fr, avail)
    if guarantee and n >= len(by_theme):
        for t in by_theme:  # guarantee coverage: take from the theme with the most fresh images
            while quota[t] < 1:
                donor = max((d for d in quota if quota[d] > 1), key=lambda d: (fr[d], quota[d]), default=None)
                if donor is None:
                    break
                quota[donor] -= 1
                quota[t] += 1
    picked: list[Suggestion] = []
    for t, srcs in by_theme.items():
        queues = [v for _, v in sorted(srcs.items())]
        got = 0
        while got < quota[t] and any(queues):
            for qu in queues:
                if qu and got < quota[t]:
                    picked.append(qu.pop(0))
                    got += 1
    return picked


def seed_queries(
    theme: str, tcfg: dict, templates: dict, cfg: dict, eras: list[str], seed: int = 0
) -> list[str]:
    """Queries for a theme with no keeps: its themes.yaml keywords x amateur/era signals."""
    kws = [str(k) for k in tcfg.get("keywords", [])]
    tpl = templates.get("themes", {}).get(theme, {})
    kws += [str(x) for x in tpl.get("subjects", [])]
    signals = list(cfg["seed_signals"])
    out: list[str] = []
    seen_kw: set[str] = set()
    for i, kw in enumerate(dict.fromkeys(kws)):
        if kw.lower() in seen_kw:
            continue
        seen_kw.add(kw.lower())
        for j in range(2):  # two different signals per keyword
            sig = signals[(i * 2 + j + seed) % len(signals)]
            era = eras[(i + j + seed) % len(eras)]
            out.append(f"{kw} {sig} {era}")
    return out


def plan_round(
    items: list[Suggestion], budget: int, fresh: dict[str, int], explore_share: float = 0.4
) -> tuple[list[Suggestion], dict[str, int]]:
    """The lines to run first: `explore_share` of the budget from explore items, the rest from the others.

    Each part is spread over themes by `spread_queries` (fewest fresh images first). Returns (items, plan).
    """
    n_x = round(budget * explore_share) if budget >= 2 else 0
    plan: dict[str, int] = {}
    first: list[Suggestion] = []
    # exploration first, spread evenly over themes (no `fresh` weighting); a short pool frees budget
    for part, k, fr in (
        ([i for i in items if i.explore], n_x, {}),
        ([i for i in items if not i.explore], None, fresh),
    ):
        by_key = {(s.theme, s.query): s for s in part}
        want = budget - len(first) if k is None else k
        chosen, sub = spread_queries([(s.theme, s.query) for s in part], want, fr)
        first += [by_key[c] for c in chosen]
        for t, c in sub.items():
            plan[t] = plan.get(t, 0) + c
    return first, plan


def write_suggestions(
    path: Path,
    items: list[Suggestion],
    first: list[Suggestion] | None = None,
    plan: dict[str, int] | None = None,
    budget: int = 10,
    proven: list[tuple[str, float]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# PROPOSED queries (not searched). Copy the ones you like into media/queries.txt.",
        "# Format: theme | query. Lines starting with # are ignored.",
    ]
    if first is not None and plan is not None:
        lines += [
            "#",
            f"# BUDGET PLAN for a {budget}-search round (neediest themes first): "
            + ", ".join(f"{t}={k}" for t, k in plan.items() if k),
            "# RUN THESE FIRST (copy these lines to media/queries.txt):",
            *[f"#   {i}. {s.theme} | {s.query}" for i, s in enumerate(first, 1)],
            f"#   ({sum(s.explore for s in first)} of {len(first)} are EXPLORE: new niches, no keeps yet)",
            "#",
        ]
    if proven:
        lines += [
            "# PROVEN queries so far (keeps per search): " + "; ".join(f"{q} = {k:g}" for q, k in proven[:8]),
            "#",
        ]
    for s in items:
        lines += [f"# {s.source}: {s.why} (score {s.score:.2f})", f"{s.theme} | {s.query}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plan_budget(n: int, fresh: dict[str, int], available: dict[str, int] | None = None) -> dict[str, int]:
    """Split n searches over themes, favouring themes with the fewest fresh images.

    Weight = 1 / (1 + fresh). Largest-remainder rounding; themes with no queries left get nothing
    and their share goes to the others.
    """
    themes = [t for t in fresh if available is None or available.get(t, 0) > 0]
    plan = dict.fromkeys(fresh, 0)
    cap = {t: (available[t] if available is not None else n) for t in themes}
    left = n
    while left > 0 and themes:
        w = {t: 1.0 / (1 + fresh[t]) for t in themes}
        tot = sum(w.values())
        share = {t: left * w[t] / tot for t in themes}
        give = {t: min(int(share[t]), cap[t] - plan[t]) for t in themes}
        rest = left - sum(give.values())
        for t in sorted(themes, key=lambda t: (-(share[t] - int(share[t])), fresh[t], t)):
            if rest > 0 and give[t] < cap[t] - plan[t]:
                give[t] += 1
                rest -= 1
        got = sum(give.values())
        if got == 0:
            break
        for t, g in give.items():
            plan[t] += g
        left -= got
        themes = [t for t in themes if plan[t] < cap[t]]
    return plan


def spread_queries(
    ranked: list[tuple[str, str]], n: int, fresh: dict[str, int]
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Pick up to n queries across themes per plan_budget; neediest theme first. Returns (queries, plan)."""
    per: dict[str, list[tuple[str, str]]] = {}
    for tq in ranked:
        per.setdefault(tq[0], []).append(tq)
    fr = {t: fresh.get(t, 0) for t in per}
    plan = plan_budget(n, fr, {t: len(v) for t, v in per.items()})
    out: list[tuple[str, str]] = []
    for t in sorted(per, key=lambda t: (fr[t], t)):
        out += per[t][: plan[t]]
    return out, plan
