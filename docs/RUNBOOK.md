# Runbook

Target: Ubuntu VM, 4 cores, 4 GB RAM, no GPU. Commands assume a clone of
`https://github.com/songexile/media-render-node.git` and `.venv`.

## First boot

```bash
git clone https://github.com/songexile/media-render-node.git
cd media-render-node
bash scripts/install_ubuntu.sh
.venv/bin/python -m music_slideshow doctor
bash scripts/install_systemd_user.sh    # or the cron installers
```

`doctor` exits 1 only when the machine cannot render (missing ffmpeg or required Python packages).

## Health

```bash
.venv/bin/python -m music_slideshow doctor
curl -sS http://127.0.0.1:8765/healthz
systemctl --user status music-slideshow-picker.service
journalctl --user -u music-slideshow-picker.service -n 50
```

## Deploy and rollback

```bash
export MS_DEPLOY_SERVER=user@host
bash scripts/deploy-vm.sh --revision <sha>            # plan
bash scripts/deploy-vm.sh --revision <sha> --apply    # install
# rollback: apply the previous published SHA
bash scripts/deploy-vm.sh --revision <previous-sha> --apply
```

A failed `doctor` during apply restores the files that were changed. If SSH drops mid-apply, inspect
`~/slideshow-releases/` before retrying.

## Picker bind and auth

Default is localhost. To listen on a Tailscale or LAN address:

```bash
MS_PICKER_HOST=100.64.0.10 MS_PICKER_TOKEN=... \
  .venv/bin/python -m music_slideshow clips picker --port 8765
```

Do not bind `0.0.0.0` without a token on a network you do not trust.

## Disk and logs

```bash
bash scripts/cleanup_out.sh --dry-run
bash scripts/backup_export.sh
df -h
journalctl --disk-usage
```

Optional host configs (need sudo, only when you choose to install them):
`systemd/logrotate-music-slideshow`, `systemd/journald-music-slideshow.conf`.

## Troubleshooting

| Symptom | Check |
|---|---|
| `doctor` fail on ffmpeg | `ffmpeg -version`; re-run `install_ubuntu.sh` |
| Picker connection refused | bind host, `ss -lntp \| grep 8765`, unit status |
| 401 from picker | `Authorization: Bearer $MS_PICKER_TOKEN` |
| Deploy refused: live edits | reconcile the named file with Git, then retry |
| Queue fill skipped | `out/queue/.lock`, another render running, `queue status` |
| Disk full | `cleanup_out.sh`, backup retention `MS_BACKUP_KEEP`, journald caps |
| Out of memory | confirm `MemoryMax` on the units; run one CLIP/render job at a time |
