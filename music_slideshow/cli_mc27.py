"""MC-27 commands: jobs (watchdog), ig (Instagram insights), bandit, formats, queue.

Registered by `cli.build_parser` through `register(sub)`; each command follows the `--json` contract of cli.py
(stdout = one JSON object, human lines to stderr, exit 0 ok / 1 failed / 2 bad input)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _cli():
    from . import cli

    return cli


def _err(code: str, message: str, exit_code: int = 2):
    return _cli().CliError(code, message, exit_code)


def _emit(args, **fields: Any) -> None:
    _cli()._emit(args, **fields)


def _say(msg: str) -> None:
    print(msg)


# ------------------------------------------------------------------ jobs


def cmd_jobs(args) -> int:
    from . import jobs as J

    root = Path.cwd()
    store = J.Store(root, Path(args.jobs_dir) if args.jobs_dir else None)
    a = args.action
    try:
        if a == "list":
            items = store.all()
            for j in items:
                _say(J.summary_line(j))
            if not items:
                _say(f"no jobs in {store.dir}")
            _emit(args, jobs=[j.to_dict() for j in items])
            return 0
        if a == "status":
            j = store.get(args.id)
            _say(J.summary_line(j))
            _say(f"log: {J.newest_log(j, root) or '-'}")
            for h in j.history[-8:]:
                _say(
                    f"  {h.get('at')} {h.get('event')} "
                    + " ".join(f"{k}={v}" for k, v in h.items() if k not in ("at", "event"))
                )
            _emit(args, job=j.to_dict(), log=str(J.newest_log(j, root) or ""))
            return 0
        if a == "add":
            extra = {
                k: v
                for k, v in {
                    "runner_pid_file": args.runner_pid_file,
                    "tmux_session": args.tmux_session,
                    "log_glob": args.log_glob,
                    "progress_file": args.progress_file,
                    "max_turns": args.max_turns,
                }.items()
                if v is not None
            }
            j = store.add(
                args.id,
                args.prompt,
                args.done_marker,
                args.session_id,
                started=args.started,
                status="running" if args.started else "queued",
                **extra,
            )
            _say(f"added {j.id} ({j.status}); the watchdog picks it up on its next run")
            _emit(args, job=j.to_dict())
            return 0
        if a in ("stop", "resume"):
            j = store.get(args.id)
            if a == "stop":
                j.status, j.resume_at, j.reason = "stopped", None, "stopped by hand (jobs stop)"
                j.history.append({"at": J.iso(J.now_utc()), "event": "stopped"})
                _say(f"{j.id}: stopped; the watchdog leaves it alone (a running claude is NOT killed)")
            else:
                if j.status == "done":
                    raise J.JobError(f"{j.id} is done; nothing to resume")
                j.status, j.resume_at, j.reason = (
                    ("paused_limit" if j.started else "queued"),
                    None,
                    "manual nudge",
                )
                if args.reset_attempts:
                    j.attempts = 0
                j.notices = [n for n in j.notices if n != "failed"]
                j.history.append({"at": J.iso(J.now_utc()), "event": "nudged"})
                _say(f"{j.id}: will be (re)started on the next watchdog run (or run `jobs watchdog` now)")
            store.save(j)
            _emit(args, job=j.to_dict())
            return 0
        if a == "watchdog":
            log_path = store.dir / "watchdog.log"

            def log(msg: str) -> None:
                line = f"[{J.iso(J.now_utc())}] {msg}"
                print(line, file=sys.stderr)
                store.dir.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a") as f:
                    f.write(line + "\n")

            wd = J.Watchdog(
                store,
                notify=J.telegram_notifier(args.dry_run_telegram, log),
                log=log,
                claude_bin=args.claude_bin or J.CLAUDE_BIN,
                slack_min=args.slack_min,
            )
            if args.no_launch:
                wd.launch = lambda name, line: log(f"(no-launch) would start tmux {name}: {line[:200]}")
            try:
                with J.watchdog_lock(store.dir):
                    res = wd.tick()
            except J.Busy:
                log("another watchdog run holds the lock; exiting")
                _emit(args, busy=True, results=[])
                return 0
            log(
                f"tick: {len(res)} active job(s) "
                + "; ".join(f"{r['id']} {r['from']}->{r['status']} ({r['action']})" for r in res)
            )
            _emit(args, busy=False, results=res)
            return 0
    except J.JobError as e:
        raise _err("jobs", e.message, e.exit_code) from None
    raise _err("bad_args", f"unknown jobs action {a}")


def _add_jobs(sub) -> None:
    jp = sub.add_parser(
        "jobs",
        help="overnight Claude jobs + the auto-resume watchdog (list/status/add/stop/resume/watchdog)",
        description="Queue state: out/jobs/<id>.json. The watchdog (cron */15, scripts/watchdog.sh) resumes "
        "a "
        "job's SAME Claude session after a usage limit, retries a crashed run (max 6), and sends Telegram "
        "notices (done / paused until / resumed / failed). It never touches a job whose runner pid, tmux "
        "session or claude process is alive.",
    )
    jp.add_argument("--jobs-dir", default=None, help="state dir (default out/jobs)")
    js = jp.add_subparsers(dest="action", required=True)
    js.add_parser("list", help="every job, one line each")
    s = js.add_parser("status", help="one job: status, attempts, resume time, log, last events")
    s.add_argument("id")
    s = js.add_parser("add", help="queue a job (a prompt file + done marker; the watchdog starts it)")
    s.add_argument("--id", required=True)
    s.add_argument("--prompt", required=True, help="prompt file (repo-relative)")
    s.add_argument("--done-marker", required=True, help="file the job writes LAST when it is finished")
    s.add_argument("--session-id", default=None, help="fixed Claude session id (default: a new uuid)")
    s.add_argument("--started", action="store_true", help="the session already runs (e.g. under a runner)")
    s.add_argument(
        "--runner-pid-file", default=None, help="pid file of an external runner (alive = hands off)"
    )
    s.add_argument("--tmux-session", default=None, help="tmux session of an external runner")
    s.add_argument("--log-glob", default=None, help="glob of the runner's claude logs (newest = last log)")
    s.add_argument("--progress-file", default=None, help="progress notes named in the continue prompt")
    s.add_argument("--max-turns", type=int, default=None)
    s = js.add_parser("stop", help="mark stopped: the watchdog leaves it alone")
    s.add_argument("id")
    s = js.add_parser("resume", help="manual nudge: (re)start on the next watchdog run")
    s.add_argument("id")
    s.add_argument("--reset-attempts", action="store_true")
    s = js.add_parser("watchdog", help="one watchdog pass (cron runs this every 15 min)")
    s.add_argument("--dry-run-telegram", action="store_true", help="log the notices, send nothing")
    s.add_argument("--claude-bin", default=None, help="claude binary (tests / simulation: a fake one)")
    s.add_argument("--slack-min", type=int, default=2, help="minutes after the reset before resuming")
    s.add_argument("--no-launch", action="store_true", help="never start anything (log what would start)")
    for p in js.choices.values():
        p.add_argument("--json", dest="json_sub", action="store_true", default=argparse.SUPPRESS)
        p.add_argument("--jobs-dir", dest="jobs_dir", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    jp.set_defaults(func=cmd_jobs)


# ------------------------------------------------------------------ ig (Instagram insights)


def _ig_client(root: Path):
    from .optional import load

    IG = load("ig_insights")
    if IG is None:
        raise _err("missing_module", "ig_insights is not installed in this checkout", 2)

    tok = IG.token_from_env(root)
    if not tok:
        raise _err(
            "no_token",
            "IG_ACCESS_TOKEN is not set in .env: follow docs/IG_API_SETUP.md "
            "(put it in with nano on render-node; never paste it into chat / Telegram). Nothing pulled.",
            2,
        )
    if IG.token_kind(tok) == "facebook":
        raise _err("wrong_token_kind", IG.WRONG_KIND, 2)
    ver = IG.read_env(root).get("IG_API_VERSION", IG.API_VERSION).strip()
    return IG.Client(tok, version=ver)


def _ig_notify(text: str) -> None:
    from .optional import load

    TG = load("telegram_io")
    if TG is None:
        return
    try:
        TG.make_sender().send_text(text)
    except TG.TgError as e:
        print(f"telegram: {e.message}", file=sys.stderr)


def cmd_ig(args) -> int:
    from .optional import load

    IG = load("ig_insights")
    if IG is None:
        raise _err("missing_module", "ig_insights is not installed in this checkout", 2)

    root, out = Path.cwd(), Path(args.out)
    a = args.action
    now = IG.now_utc()
    if a == "status":
        st = IG.status(root, out, now)
        if st["token_kind"] == "facebook":
            _say(IG.WRONG_KIND)
        _say(
            f"token {'present' if st['token_present'] else 'MISSING (see docs/IG_API_SETUP.md)'}"
            f" ({st['token_kind']}); "
            f"expires {st['token_expires_at'] or 'unknown'}; last pull {st['last_pull'] or 'never'}; "
            f"posts {st['posts']}, snapshots {st['snapshots']}"
        )
        if st["last_error"]:
            _say(f"last error: {st['last_error']}")
        if st["metrics_available"] or st["metrics_unsupported"]:
            _say(f"metrics available: {', '.join(st['metrics_available']) or '-'}")
            _say(f"metrics unsupported: {', '.join(st['metrics_unsupported']) or '-'}")
        _emit(args, **st)
        return 0
    try:
        try:
            client = _ig_client(root)
        except Exception as e:  # songs1: the songs page shows why auto-match is off (one line, no traceback)
            if a == "pull" and not getattr(args, "dry_run", False):
                IG.note_auto_match_off(out, str(getattr(e, "message", e)).split(":")[0][:120], now)
            raise
        if a == "whoami":
            info = IG.whoami(client)
            _say(
                f"@{info.get('username')} ({info.get('account_type')}, {info.get('media_count')} posts); "
                "token works"
            )
            _emit(args, **info)
            return 0
        if a == "refresh":
            res = IG.refresh(root, out, client, now, dry_run=args.dry_run)
            if res.get("refreshed"):
                _say(f"token refreshed (stored in .env); expires {res['expires_at']}")
            else:
                _say(f"dry run: refresh due={res.get('due')} ({res.get('why')})")
            _emit(args, **res)
            return 0
        if a == "pull":
            st = IG.load_state(out)
            IG.note_token(st, client.token, now)
            due, why = IG.refresh_due(st, now)
            refreshed: dict = {}
            if due and not args.dry_run and not args.no_refresh:
                try:
                    refreshed = IG.refresh(root, out, client, now)
                    _say(f"token refreshed; expires {refreshed['expires_at']}")
                except IG.IgError as e:
                    st = IG.load_state(out)
                    st["last_refresh_error"] = e.message
                    IG.save_state(out, st)
                    _say(f"token refresh failed: {e.message}")
            res = IG.pull(
                root,
                out,
                client,
                now,
                dry_run=args.dry_run,
                force=args.force,
                log=lambda m: print(m, file=sys.stderr),
            )
            _say(
                f"@{res['username']}: {res['media']} media ({res['reels']} reels); matched "
                f"{len(res['matched'])} posted renders; {len(res['snapshots'])} snapshot(s)"
                + (" (dry run, nothing written)" if args.dry_run else "")
            )
            for u in res["unmatched_posted"]:
                _say(f"  not matched yet (add the link: posted <link>): {u}")
            st = IG.load_state(out)
            warn = IG.expiry_warning(st, now)
            day = now.date().isoformat()
            if warn and not args.dry_run and st.get("last_expiry_warn_day") != day:
                _ig_notify(warn)
                st["last_expiry_warn_day"] = day
                IG.save_state(out, st)
            _emit(args, **res, refreshed=refreshed, refresh_due=due, refresh_why=why, expiry_warning=warn)
            return 0
    except IG.IgError as e:
        if not getattr(args, "dry_run", False):
            st = IG.load_state(out)
            st["last_error"] = f"{IG.iso(now)} {a}: {e.message}"
            IG.save_state(out, st)
            if a == "pull":
                IG.note_auto_match_off(out, f"API error: {e.message}", now)
        raise _err("ig_api", f"ig {a}: {e.message}", e.exit_code) from None
    raise _err("bad_args", f"unknown ig action {a}")


def _add_ig(sub) -> None:
    ip = sub.add_parser(
        "ig",
        help="Instagram insights (API with Instagram Login): whoami / pull / status / refresh",
        description="Reads IG_ACCESS_TOKEN from .env (never printed). pull: /me/media -> match posted "
        "renders "
        "by shortcode -> per-reel insights snapshots (1 h / 24 h / 72 h / 7 d) into out/posting/posts.json. "
        "Setup: docs/IG_API_SETUP.md.",
    )
    isub = ip.add_subparsers(dest="action", required=True)
    isub.add_parser("whoami", help="check the token: username, account type (no secrets)")
    sp = isub.add_parser("pull", help="match posts + take due insight snapshots (cron every 6 h)")
    sp.add_argument("--dry-run", action="store_true", help="call the API (read-only), write nothing")
    sp.add_argument("--force", action="store_true", help="snapshot every matched post now (slot adhoc)")
    sp.add_argument("--no-refresh", action="store_true", help="never refresh the token in this run")
    isub.add_parser("status", help="token present / expiry / last pull / metrics (offline)")
    sp = isub.add_parser("refresh", help="refresh the long-lived token (>= 24 h old); new one -> .env")
    sp.add_argument("--dry-run", action="store_true", help="say whether a refresh is due; change nothing")
    for q in isub.choices.values():
        q.add_argument("--json", dest="json_sub", action="store_true", default=argparse.SUPPRESS)
    ip.set_defaults(func=cmd_ig)


# ------------------------------------------------------------------ shared: song + footage


def _song_ctx(song_arg: str | None, out: Path):
    """(song, analysis, footage, library, config dir) for the clip-led MC-27 commands."""
    from . import clipled as CLD
    from . import reel_queue as RQ
    from .audio import beats as B
    from .library.index import Library
    from .paths import Paths

    paths = Paths(Path.cwd())
    song = Path(song_arg or RQ.load_config(paths.config)["song"])
    if not song.is_file():
        raise _err("no_song", f"song file not found: {song}")
    fo = CLD.Footage.load(paths.media / "shots", paths.config, Path("media/clips"))
    if not fo.doc.get("shots"):
        raise _err("no_shots", "no APPROVED clip in the shot catalogue (approve in the clips picker first)")
    analysis = B.analyse(song, None, out / ".cache")
    return song, analysis, fo, Library(paths.library), paths.config


# ------------------------------------------------------------------ formats


def add_mc34_flags(p) -> None:
    """MC-34 flags (formats render / themes / queue fill); None = config/formats.yaml (defaults 2 / 2 / 0.8 /
    2.0)."""
    p.add_argument(
        "--cut-beats", type=int, default=None,
        help="shot 1 = one beat, then a cut every N beats (default config/formats.yaml: 2; 1 = old)",
    )  # fmt: skip
    p.add_argument(
        "--build-drop-cut-beats", type=int, default=None,
        help="build format: cut every N beats after the drop (default build_drop_cut_beats = 2)",
    )  # fmt: skip
    p.add_argument(
        "--min-clip-share", type=float, default=None,
        help="clip floor 0..1 (default min_clip_share 0.8; 0 = off): below it fall back to longshot / loop, "
        "then another unpaused niche, else render stills-padded and log it",
    )  # fmt: skip
    p.add_argument(
        "--min-moment-gap", dest="min_moment_gap_s", type=float, default=None,
        help="seconds between several segments cut from one long approved clip (default 2.0)",
    )  # fmt: skip


def mc34_kwargs(st: dict) -> dict:
    """render_format / plan_with_floor keyword args from resolved settings."""
    return {
        "cut_beats": st["cut_beats"],
        "build_drop_cut_beats": st["build_drop_cut_beats"],
        "min_moment_gap_s": st["min_moment_gap_s"],
        "fallback_formats": st["floor_fallback_formats"],
        "max_niches": st["floor_max_niches"],
    }


def cmd_formats(args) -> int:
    from . import formats as F
    from . import niches as NI

    if args.action == "list":
        for f in F.FORMATS:
            _say(f"{f:<9} {F.DESCRIPTIONS[f]}{'  (default)' if f == F.DEFAULT_FORMAT else ''}")
        _emit(args, formats=[{"name": f, "description": F.DESCRIPTIONS[f]} for f in F.FORMATS])
        return 0
    out = Path(args.out)
    song, analysis, fo, lib, cdir = _song_ctx(args.song, out)
    paused = NI.load(cdir)
    if paused.any_part(args.niche):
        raise _err("paused", NI.refusal(args.niche, "niche"))
    from .clipled import song_id

    try:
        st = F.resolve_settings(cdir, args)
        kw = mc34_kwargs(st)
        planned, floor = F.plan_with_floor(
            song, analysis, fo, args.niche, args.format, min_clip_share=st["min_clip_share"], lib=lib,
            seed=args.seed, exclude_vibes=sorted(paused.vibes), config_dir=cdir,
            log=lambda m: print(m, file=sys.stderr), **kw,
        )  # fmt: skip
    except F.FormatError as err:
        raise _err("bad_args", str(err)) from None
    fmt, niche = planned.fmt, planned.niche
    dest = Path(args.dest) / song_id(song) / fmt
    rid = f"{song_id(song)}-{fmt}-{niche}"
    outf = dest / f"{rid}{'_preview' if args.preview else ''}.mp4"
    k = 2
    while outf.exists():
        outf = dest / f"{rid}-{k}{'_preview' if args.preview else ''}.mp4"
        k += 1
    try:
        e = F.render_format(
            song,
            analysis,
            fo,
            niche,
            fmt,
            outf,
            lib=lib,
            look=args.look,
            seed=args.seed,
            preview=args.preview,
            dry_run=args.dry_run,
            render_id=outf.stem.removesuffix("_preview"),
            exclude_vibes=sorted(paused.vibes),
            log=lambda m: print(m, file=sys.stderr),
            planned=planned,
            clip_floor=floor,
            **kw,
        )
    except F.FormatError as err:
        raise _err("bad_args", str(err)) from None
    if not args.dry_run:
        (outf.with_suffix(".json")).write_text(dumps(e))
    _say(
        f"{e['format']} {e['niche']}: {e['duration']:.2f}s from {e['start']:.2f}s ({e['section']}), "
        f"{e['n_cuts']} cuts (cut {e['cut_beats']} beats), clip share {e['clip_share']:.2f}, "
        f"{e['filler_stills']} stills, clip floor fallback {floor['fallback']} -> {e['file']}"
        + (" (dry run)" if args.dry_run else "")
    )
    _emit(args, **e)
    return 0


def _add_formats(sub) -> None:
    fp = sub.add_parser(
        "formats",
        help="reel formats (cuts / loop / longshot / build / split): list them or render one clip-led reel",
        description="Every format: approved clips only (video-first), cut on the beat grid, stretch, no "
        "zoom / "
        "Ken Burns / shake, no captions, no hook text, loop on. `formats list` explains each one.",
    )
    fs = fp.add_subparsers(dest="action", required=True)
    fs.add_parser("list", help="the formats and how each differs")
    r = fs.add_parser("render", help="render ONE reel of a format for a niche (vibe)")
    r.add_argument("--song", default=None, help="audio file (default: config/queue.yaml song)")
    r.add_argument("--niche", required=True, help="vibe, e.g. night_drive / travel / street_racing")
    r.add_argument("--format", required=True, choices=["cuts", "loop", "longshot", "build", "split"])
    r.add_argument("--look", default="none", choices=["none", "valencia_xpro"])
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--dest", default="out/formats")
    r.add_argument("--preview", action="store_true", help="540x960 quick encode")
    r.add_argument("--dry-run", action="store_true", help="plan only")
    add_mc34_flags(r)
    for q in fs.choices.values():
        q.add_argument("--json", dest="json_sub", action="store_true", default=argparse.SUPPRESS)
    fp.set_defaults(func=cmd_formats)


def themes_format_batch(song, analysis, fo, vibes, lib, dest: Path, fmt: str, args, paused_vibes) -> dict:
    """`themes --format F`: one reel of format F per theme, shaped like a clipled batch (A-D sheet,
    keep B)."""
    from . import clipled as CLD
    from . import formats as F
    from .paths import Paths

    t = CLD._now()
    sid = CLD.song_id(song)
    stamp = t.strftime("%m%d-%H%M")
    batch_id = f"{sid}-{fmt}-{stamp}"
    entries = []
    cdir = Paths(Path.cwd()).config
    try:
        st = F.resolve_settings(cdir, args)
    except F.FormatError as err:
        raise CLD.ClipLedError(str(err)) from None
    for k, vibe in enumerate(vibes):
        rid = f"{sid}-{vibe}-{fmt}-{stamp}"
        out = Path(dest) / sid / vibe / f"{rid}{'_preview' if args.preview else ''}.mp4"
        try:
            planned, floor = F.plan_with_floor(
                song, analysis, fo, vibe, fmt, min_clip_share=st["min_clip_share"], lib=lib, seed=args.seed,
                exclude_vibes=paused_vibes, config_dir=cdir, skip_niches=set(vibes),
                log=lambda m: print(m, file=sys.stderr), **mc34_kwargs(st),
            )  # fmt: skip
            e = F.render_format(
                song,
                analysis,
                fo,
                vibe,
                fmt,
                out,
                lib=lib,
                seed=args.seed,
                preview=args.preview,
                dry_run=args.dry_run,
                clips_dir=Path(args.clips),
                render_id=rid,
                exclude_vibes=paused_vibes,
                now=t,
                log=lambda m: print(m, file=sys.stderr),
                planned=planned,
                clip_floor=floor,
                **mc34_kwargs(st),
            )
        except F.FormatError as err:
            raise CLD.ClipLedError(str(err)) from None
        e.update(
            render_id=rid,
            batch_id=batch_id,
            letter=CLD.LETTERS[k],
            section_id=e["section"],
            cut_mode="beat",
            distinct_shots=len(e["shot_numbers"]),
            plan_thumbs=[],
            mode="clip_led",
            cut_times=e["cuts"],
            cuts=e["n_cuts"],
        )
        entries.append(e)
    return {
        "batch_id": batch_id,
        "song_id": sid,
        "song": str(song),
        "created_at": CLD._iso(t),
        "start": entries[0]["start"] if entries else None,
        "section_id": entries[0]["section"] if entries else "",
        "duration": entries[0]["duration"] if entries else 0.0,
        "cut_mode": fmt,
        "format": fmt,
        "cuts": entries[0]["n_cuts"] if entries else 0,
        "seed": args.seed,
        "renders": entries,
        "dry_run": args.dry_run,
        "preview": args.preview,
    }


# ------------------------------------------------------------------ bandit


def cmd_bandit(args) -> int:
    from . import bandit as BD
    from . import reel_queue as RQ

    out = Path(args.out)
    song, analysis, fo, _lib, cdir = _song_ctx(args.song, out)
    cfg = BD.load_config(cdir)
    arms, niches, notes = BD.available_arms(fo, analysis, cdir, cfg)
    tried: dict[tuple[str, str], int] = {}
    for m in RQ.items(out):
        key = (str(m.get("niche")), str(m.get("format")))
        tried[key] = tried.get(key, 0) + 1
    bd = BD.Bandit(arms, cfg, BD.observations(out, cfg), tried=tried)
    picks = bd.pick(args.n, seed=args.seed)
    rep = bd.report()
    _say(BD.format_report(rep, picks))
    for n_ in notes:
        print(f"note: {n_}", file=sys.stderr)
    _emit(args, **rep, niches=niches, notes=notes, picks=[c.to_dict() for c in picks])
    return 0


def _add_bandit(sub) -> None:
    bp = sub.add_parser(
        "bandit",
        help="Thompson-sampling bandit over niche x format (+ look): report / pick",
        description="Arms = unpaused niches with enough approved clips x the formats they can make. Reward = "
        "retention (avg watch / reel length) + a little shares+saves per view, decayed (config/bandit.yaml).",
    )
    bs = bp.add_subparsers(dest="action", required=True)
    for name, h in (
        ("report", "posteriors, counts and what it would pick next"),
        ("pick", "the next N picks"),
    ):
        q = bs.add_parser(name, help=h)
        q.add_argument("--n", type=int, default=4)
        q.add_argument("--song", default=None)
        q.add_argument("--seed", type=int, default=None)
        q.add_argument("--json", dest="json_sub", action="store_true", default=argparse.SUPPRESS)
    bp.set_defaults(func=cmd_bandit)


# ------------------------------------------------------------------ queue


def cmd_queue(args) -> int:
    from . import jobs as J
    from . import reel_queue as RQ
    from .paths import Paths

    root, out = Path.cwd(), Path(args.out)
    cdir = Paths(root).config
    if args.action == "status":
        st = RQ.status(root, out, cdir)
        _say(f"queue: {st['fresh']}/{st['target']} fresh reel(s) ready to post (song {st['song']})")
        for r in st["items"]:
            _say(
                f"  {r['id']}: {r['format']} {r['niche']} look {r['look']} {float(r['duration'] or 0):.1f}s "
                f"clips {float(r['clip_share'] or 0):.2f} [{r['state']}]"
            )
        _emit(args, **st)
        return 0
    # fill
    if args.at_nz_hour is not None:
        nz = J.now_utc().astimezone(J.NZ)
        if nz.hour != args.at_nz_hour:
            _say(f"queue fill: not {args.at_nz_hour}:00 in NZ (now {nz:%H:%M}); nothing to do")
            _emit(args, action="none", reason="hour guard")
            return 0
    heavy = RQ.heavy_jobs()
    if heavy and not args.ignore_busy:
        _say(
            "queue fill: another heavy job is running; skipped (next cron run refills):\n  "
            + "\n  ".join(heavy)
        )
        _emit(args, action="skipped", reason="heavy job running", jobs=heavy)
        return 0
    cfg = RQ.load_config(cdir)
    target = args.target or cfg["target"]
    try:
        with RQ.fill_lock(out):
            from . import niches as NI

            have = RQ.fresh(root, out, NI.load(cdir))
            if len(have) >= target:
                _say(f"queue fill: buffer full ({len(have)}/{target}); nothing rendered")
                _emit(args, action="none", reason="buffer full", fresh=len(have), target=target)
                return 0
            song_arg, song_why = args.song, "--song"
            if not song_arg:
                sp, song_why = RQ.pick_song(root, out, cfg)
                song_arg = str(sp)
            print(f"queue fill: song {song_arg} ({song_why})", file=sys.stderr)
            song, analysis, fo, lib, _c = _song_ctx(song_arg, out)
            res = RQ.fill(
                root,
                out,
                song=song,
                analysis=analysis,
                fo=fo,
                lib=lib,
                config_dir=cdir,
                target=target,
                dry_run=args.dry_run,
                preview=args.preview or bool(cfg.get("preview")),
                max_new=args.max_new,
                seed=args.seed,
                log=lambda m: print(m, file=sys.stderr),
                settings=_queue_settings(cdir, args),
            )
    except RQ.Busy as e:
        _say(f"queue fill: {e}; skipped")
        _emit(args, action="skipped", reason=str(e))
        return 0
    except RQ.QueueError as e:
        raise _err("queue", e.message, e.exit_code) from None
    for ent in res["rendered"]:
        cf = ent.get("clip_floor") or {}
        _say(
            f"  {ent['id']}: {ent['format']} {ent['niche']} look {ent['look']} "
            f"{ent['duration']:.1f}s clips {float(ent.get('clip_share') or 0):.2f} "
            f"fallback {cf.get('fallback', 'none')} -> {ent['file']}"
        )
    _say(
        f"queue fill: {res['action']}, {len(res['rendered'])} new; "
        f"fresh now {res.get('fresh_after')}/{target}"
    )
    _emit(args, **res)
    return 0


def _queue_settings(cdir: Path, args) -> dict:
    from . import formats as F

    try:
        return F.resolve_settings(cdir, args)
    except F.FormatError as err:
        raise _err("bad_args", str(err)) from None


def _add_queue(sub) -> None:
    qp = sub.add_parser(
        "queue",
        help="always-ready buffer of rendered, unposted reels (fill / status)",
        description="queue fill keeps config/queue.yaml `target` (4) fresh reels of unpaused niches, mixed "
        "formats, chosen by the bandit, for the current song, in out/queue/<id>/. tg remind offers them "
        "first.",
    )
    qs = qp.add_subparsers(dest="action", required=True)
    qs.add_parser("status", help="what is waiting (format, niche, look, length, clip share)")
    f = qs.add_parser("fill", help="render missing reels until the buffer is full (one at a time)")
    f.add_argument("--song", default=None)
    f.add_argument("--target", type=int, default=None)
    f.add_argument("--max-new", type=int, default=None, help="render at most N now")
    f.add_argument("--seed", type=int, default=None)
    f.add_argument("--preview", action="store_true")
    f.add_argument("--dry-run", action="store_true", help="plan (bandit picks + cut plans), render nothing")
    f.add_argument("--at-nz-hour", type=int, default=None, help="do nothing unless it is H:xx in NZ (cron)")
    f.add_argument("--ignore-busy", action="store_true", help="run even if another heavy job is running")
    add_mc34_flags(f)
    for q in qs.choices.values():
        q.add_argument("--json", dest="json_sub", action="store_true", default=argparse.SUPPRESS)
    qp.set_defaults(func=cmd_queue)


# ------------------------------------------------------------------ registration


def register(sub) -> None:
    from .optional import load

    _add_jobs(sub)
    if load("ig_insights") is not None:
        _add_ig(sub)
    _add_formats(sub)
    _add_bandit(sub)
    _add_queue(sub)


def dumps(x: Any) -> str:
    return json.dumps(x, indent=1, default=str)
