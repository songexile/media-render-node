# media-render-node

[![ci](https://github.com/songexile/media-render-node/actions/workflows/ci.yml/badge.svg)](https://github.com/songexile/media-render-node/actions/workflows/ci.yml)

Self-hosted, CPU-only media pipeline that turns a local song and approved stills or clips into short
beat-synced 9:16 videos. It is built to run on a small Ubuntu VM (4 CPU cores, 4 GB RAM, no GPU) under
Proxmox, with Docker or a plain venv, systemd or cron, and a guarded SSH deploy.

This public tree is an infrastructure / Level 2 operations snapshot of `songexile/media-render-node`:
provisioning, health checks, queueing, backups, and a trimmed local render + review demo. Bring your
own licensed audio and footage.

## What it shows

- Ubuntu provisioning (`scripts/install_ubuntu.sh`) and a non-root Docker Compose layout
- `doctor` health checks for ffmpeg, Python packages, disk and library thinness
- systemd user units with `MemoryMax` / `CPUQuota` sized for a 4-core / 4 GB VM, plus the older cron installers
- Overnight job watchdog, prioritized render queue, allow-listed `export-data` / `import-data`
- Guarded SSH deploy with dry-run, blob-hash drift checks, locking, health check and automatic rollback
- LAN review UI bound to `127.0.0.1` by default, with `/healthz` and optional bearer-token auth

## Requirements

- Ubuntu 22.04 / 24.04 (or another Linux with Python 3.12)
- ffmpeg, 4 GB RAM recommended, no GPU
- Your own audio (`.wav` / `.mp3`) and stills or clips you have the right to use

## Quick start

```bash
git clone https://github.com/songexile/media-render-node.git
cd media-render-node
bash scripts/install_ubuntu.sh
. .venv/bin/activate
python -m music_slideshow doctor
python -m music_slideshow make-song audio/demo.wav --styles default --variants 1 --length 8 --preview
```

Docker (non-root bind mounts; secrets stay on the host):

```bash
docker compose build
docker compose run --rm app python -m music_slideshow doctor
```

Review UI (localhost only unless you set `--host` / `$MS_PICKER_HOST`):

```bash
python -m music_slideshow clips picker --host 127.0.0.1 --port 8765
curl -s http://127.0.0.1:8765/healthz
```

## Operations

| Task | Command |
|---|---|
| Health | `python -m music_slideshow doctor` |
| Deploy preview | `bash scripts/deploy-vm.sh --revision <sha> --server user@host` |
| Deploy apply | `bash scripts/deploy-vm.sh --revision <sha> --server user@host --apply` |
| systemd user units | `bash scripts/install_systemd_user.sh` |
| Backup | `bash scripts/backup_export.sh` |
| Disk retention | `bash scripts/cleanup_out.sh --dry-run` |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/RUNBOOK.md](docs/RUNBOOK.md),
[docs/DEPLOY.md](docs/DEPLOY.md) and [docs/POSTMORTEM_EXAMPLE.md](docs/POSTMORTEM_EXAMPLE.md).

## License

MIT. Copyright (c) 2026 Otis Wales. Bundled Liberation Sans remains under the SIL Open Font License.
