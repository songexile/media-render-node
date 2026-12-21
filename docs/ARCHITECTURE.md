# Architecture

`songexile/media-render-node` is a CPU-only pipeline on a 4-core, 4 GB, no-GPU Ubuntu VM (Proxmox guest).
One heavy job at a time.

Clone: `https://github.com/songexile/media-render-node.git`

```mermaid
flowchart LR
  audio[Local audio] --> beats[Beat grid]
  media[Approved stills / clips] --> plan[Cut planner]
  beats --> plan
  plan --> render[ffmpeg render]
  render --> out[out/ reels]
  picker[Review UI :8765] --> media
  queue[Queue / watchdog] --> render
  doctor[doctor] --> render
  deploy[SSH deploy helper] --> vm[Live checkout]
  backup[export-data] --> archive[data/backups]
```

## Host

| Resource | Choice |
|---|---|
| CPU | 4 cores, `CPUQuota` 350% on queue renders so SSH and the picker stay responsive |
| RAM | 4 GB; picker `MemoryMax=512M`, watchdog `1G`, queue fill `3G` |
| GPU | none; torch/CLIP optional and CPU-only when installed |
| Disk | `out/` retention, logrotate, journald caps, export-data backups |

## Processes

- **CLI** `python -m music_slideshow` — analyse, render, queue, doctor, export
- **Picker** — review UI, default bind `127.0.0.1:8765`, `/healthz`, optional bearer token
- **Watchdog** — resumes overnight jobs after a usage limit
- **Queue** — keeps a small buffer of finished renders
- **Deploy helper** — copies a published commit after blob-hash checks; rolls back if `doctor` fails

## Data that never belongs in Git

`.env`, audio, library media, `out/`, backup tarballs. `export-data` packs an allow-list only.
