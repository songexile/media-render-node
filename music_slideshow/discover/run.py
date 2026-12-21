"""discover pipeline: queries -> fetch -> score -> candidates + review sheet."""

from __future__ import annotations

import time
from collections.abc import Callable

from ..library.index import Library
from ..library.review import pending_items, write_sheet
from ..paths import Paths, load_yaml
from . import fetch as F
from . import overlay as OV
from . import queries as Q
from . import score as S
from . import suggest as Suggest


def run_discover(
    paths: Paths,
    client,
    embedder,
    theme: str | None = None,
    max_searches: int = 10,
    get: F.Getter = F.http_get,
    on_search: Callable | None = None,
    workers: int | None = None,
    overlay_detector: OV.Detector | None = None,
    pinned: bool = False,
) -> dict:
    """... -> fetch -> CLIP score -> overlay pass (MC-30) -> HTML sheet. `overlay_detector` (tests) replaces
    the ONNX text engine; `overlay.enabled: false` in config/scoring.yaml switches the pass off.
    `workers` None = `discover.download_workers` from config/scoring.yaml (default 16, clamped to [1, 24]);
    `discover.search_workers` / `discover.host_fail_limit` come from there too (MC-31).

    `pinned` (MC-33): send EXACTLY the `theme` lines of the queries file, in file order: no QueryStats
    ranking, no "skip already searched", no spread over other themes, no padding. More pinned lines than
    `max_searches` (or none) = PinnedQueryError before anything is sent."""
    templates = load_yaml(paths.config / "queries.yaml")
    themes = load_yaml(paths.config / "themes.yaml")["themes"]
    scoring = load_yaml(paths.config / "scoring.yaml")
    if not paths.queries_file.exists():
        Q.write_queries(paths.queries_file, Q.generate(templates))
        print(f"wrote {paths.queries_file} (edit it to tune queries)")
    stats = Q.QueryStats(paths.library / "query_stats.json")
    if pinned:
        queries = pinned_queries(paths.queries_file, theme, max_searches)
        plan = {str(theme): len(queries)}
        print(f"search plan (pinned, file order): {theme}={len(queries)}")
    else:
        queries = stats.rank(Q.read_queries(paths.queries_file, theme))
        # queries already searched are skipped so searches are not wasted
        queries = [tq for tq in queries if stats.data.get(tq[1], {}).get("searches", 0) == 0] or queries

        # spread the budget over themes, neediest (fewest fresh images) first
        fresh = {t: c["fresh"] for t, c in Library(paths.library).counts_per_theme().items()}
        fresh = {t: fresh.get(t, 0) for t in themes}
        queries, plan = Suggest.spread_queries(queries, max_searches, fresh)
        print("search plan: " + ", ".join(f"{t}={k}" for t, k in plan.items() if k))

    fetch_cfg = F.fetch_settings(scoring, workers)
    store = F.CandidateStore(paths.candidates)
    fetch_wall = time.perf_counter()
    counts = F.fetch_candidates(
        queries,
        client,
        store,
        max_searches,
        get,
        min_short_side=scoring.get("min_short_side", 150),
        on_search=on_search,
        stats=stats,
        workers=fetch_cfg["workers"],
        search_workers=fetch_cfg["search_workers"],
        host_fail_limit=fetch_cfg["host_fail_limit"],
    )
    counts.setdefault("timing", {})
    counts["timing"]["fetch_wall_s"] = round(time.perf_counter() - fetch_wall, 3)
    print(f"searches used this run: {counts['searches']} (cap {max_searches})")

    scores_path = paths.candidates / "scores.json"
    scores = S.load_scores(scores_path) if scores_path.exists() else []
    done = {s.id for s in scores}
    unscored = [i for i in store.items if i not in done]
    # a candidate whose file is gone (or unreadable) is never scored: no embedding, no near-dup
    # check, its store status and library rejections stay exactly as they are
    new = [i for i in unscored if S.is_readable_image(store.folder / store.items[i]["file"])]
    skipped_missing = len(unscored) - len(new)
    if skipped_missing:
        print(f"skipped {skipped_missing} candidate(s) with a missing/unreadable file (not scored)")
    lib = Library(paths.library)
    n_scored = 0
    overlay_ids: list[str] = []
    taste: dict[str, float] = {}
    t_score = time.perf_counter()
    if new:
        refs = sorted(p for p in paths.references.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        scorer = S.Scorer(embedder, themes, scoring, refs, paths.root)
        known_emb, known_ids = lib.embeddings()
        scored = scorer.score(
            new,
            [store.folder / store.items[i]["file"] for i in new],
            known_emb if len(known_ids) else None,
            known_ids,
        )
        if scorer.skipped:  # became unreadable between the check above and embedding
            skipped_missing += len(scorer.skipped)
            print(f"skipped {len(scorer.skipped)} more candidate(s) the embedder could not open")
        for s in scored:
            c = store.items[s.id]
            if s.reject_reason and not c.get("status"):  # never overwrite a decision already made
                c["status"] = "auto_rejected"
                lib.log_rejection(s.id, s.reject_reason, s.taste, c["query"], auto=True)
                stats.record_shown(c["query"])
        n_scored = len(scored)
        overlay_ids = [s.id for s in scored if not store.items[s.id].get("status")]
        taste = {s.id: s.taste for s in scored}
        scores += scored
        S.save_scores(scores_path, scores)
        store.save()
        lib.save()
        stats.save()
    else:
        stats.save()
    score_s = time.perf_counter() - t_score
    t_overlay = time.perf_counter()
    counts["overlay"] = _overlay_pass(store, lib, stats, scoring, overlay_ids, taste, overlay_detector)
    overlay_s = time.perf_counter() - t_overlay
    t_sheet = time.perf_counter()
    items = pending_items(store, scores)
    write_sheet(paths.review_dir / "sheet.html", items, list(themes))
    sheet_s = time.perf_counter() - t_sheet
    counts.setdefault("timing", {})
    counts["timing"]["score_s"] = round(score_s, 3)
    counts["timing"]["overlay_s"] = round(overlay_s, 3)
    counts["timing"]["html_sheet_s"] = round(sheet_s, 3)
    ov = counts["overlay"]
    print(
        f"timing: score {score_s:.2f}s (scored_new={n_scored}); overlay {overlay_s:.2f}s "
        f"(scanned={ov.get('scanned', 0)} drop={ov.get('drop', 0)} flagged={ov.get('flagged', 0)}); "
        f"html_sheet {sheet_s:.2f}s"
    )
    counts.update(scored_new=n_scored, skipped_missing=skipped_missing, pending=len(items))
    return counts


class PinnedQueryError(ValueError):
    """A pinned run that would not send exactly the approved lines (nothing was sent)."""


def pinned_queries(queries_file, theme: str | None, max_searches: int) -> list[tuple[str, str]]:
    """The `theme` lines of the queries file, file order, exact duplicates once. Raises PinnedQueryError when
    there is no theme, no line, or more lines than `max_searches` (a pinned list is never truncated)."""
    if not theme:
        raise PinnedQueryError("--pinned needs --theme (only that theme's lines are sent)")
    out: list[tuple[str, str]] = []
    for tq in Q.read_queries(queries_file, theme):
        if tq not in out:
            out.append(tq)
    if not out:
        raise PinnedQueryError(f"--pinned: no `{theme} | query` lines in {queries_file}; nothing sent")
    if len(out) > max_searches:
        raise PinnedQueryError(
            f"--pinned: {len(out)} {theme} lines but --max-searches {max_searches}; nothing sent "
            "(a pinned list is never cut short or reordered)"
        )
    return out


def _overlay_pass(
    store: F.CandidateStore,
    lib: Library,
    stats: Q.QueryStats,
    scoring: dict,
    ids: list[str],
    taste: dict[str, float],
    detector: OV.Detector | None,
) -> dict:
    """Overlay filter over the images scored in this run that are still pending (no status).

    drop -> auto_rejected (overlay_* reason, hidden from official sheets); flagged -> stays pending with
    `overlay.decision = flagged` (marked on the sheets); keep -> unchanged. Never touches a decided candidate.
    """
    cfg = OV.OverlayConfig.from_scoring(scoring)
    if not cfg.enabled:
        return {"scanned": 0, "status": "disabled"}
    if not ids:
        return {"scanned": 0, "status": "nothing_new"}
    if detector is None and not OV.available():
        print("WARNING: overlay filter skipped: rapidocr-onnxruntime / onnxruntime not installed")
        return {"scanned": 0, "status": "unavailable"}
    results = OV.scan([(i, store.folder / store.items[i]["file"]) for i in ids], cfg, detector=detector)
    applied = OV.apply_results(results, store.items, lib, stats, taste)
    store.save()
    lib.save()
    stats.save()
    return {**OV.summarize(results), "applied": applied, "status": "ran"}
