# Deploying to a Linux VM

The VM does not need a Git checkout or GitHub credentials. The operator machine needs SSH key
authentication and a trusted host key.

Use a reviewed, tested commit that is already on `origin`. Publishing alone does not change production.

1. Run the checks (`ruff`, `mypy`, `pytest`) in a clean Linux checkout, then push the branch.
2. Preview the changes. Record the printed starting commit for rollback.
3. Apply the same target by its full commit hash. Confirm `doctor` and check a dry-run render.

```bash
export MS_DEPLOY_SERVER=user@host
bash scripts/deploy-vm.sh --revision origin/main
# Replace the placeholder with the target SHA from the preview.
bash scripts/deploy-vm.sh --revision <target-sha> --apply
ssh "$MS_DEPLOY_SERVER" 'cd ~/music_slideshow && .venv/bin/python -m music_slideshow doctor'
```

Windows PowerShell:

```powershell
$env:MS_DEPLOY_SERVER = 'user@host'
./scripts/deploy-vm.ps1 -Revision origin/main
./scripts/deploy-vm.ps1 -Revision <target-sha> -Apply
```

Optional environment / flags: `MS_DEPLOY_DIR` (live checkout), `MS_DEPLOY_RELEASES` (staging root),
`MS_DEPLOY_HEALTH` (health command; default `python -m music_slideshow doctor`).

To roll back, preview and apply the prior published SHA with the same commands. A failed health check
restores the changed files automatically. An interrupted SSH session may require inspecting the printed
staging directory before retrying. Backups, retired files, staging copies and the current revision marker
live under `~/slideshow-releases`. Allow for disk space when retaining old releases.

The helper checks the Git blob hash for each affected file before applying. If a local edit conflicts,
compare it with GitHub and reconcile it in the clone first. Deployment holds the queue fill lock and a
separate deployment lock. Avoid deploying during other renders. Only changed files under
`music_slideshow`, `config`, `styles`, `tests`, `systemd` and the deploy helpers are managed. Other
scripts, dependencies, project YAML, cron, secrets, audio, media, library and outputs stay local.
Changes to dependencies or long-running services need a separate review. The picker is not restarted.
