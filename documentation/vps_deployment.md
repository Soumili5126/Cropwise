# VPS source deployment

The GitHub Actions workflow at `.github/workflows/deploy-vps.yml` builds the frontend, then syncs the exact commit that triggered a push to `main` into `/var/www/html/crop-price-prediction-ai/`. It packages tracked files from that commit plus the generated frontend build, so runner-only files such as `.env` and untracked local data are not included.

Configure these repository secrets in GitHub:

- `VPS_HOST`: server hostname or IPv4 address.
- `VPS_USER`: SSH account that can write in `/var/www/html/crop-price-prediction-ai/` and can run `rsync` on the server.
- `VPS_SSH_KEY`: private SSH key for that account.
- `VPS_SSH_PASSPHRASE`: passphrase for the key; it may be empty for an unencrypted key.

The workflow runs `npm ci` and `npm run build` on the GitHub runner, syncs the source and built assets, activates the existing `/var/www/html/crop-price-prediction-ai/.venv/`, installs Python requirements, runs `makemigrations`, `migrate --noinput`, and `collectstatic --noinput`, then restarts `crop-price-api.service`. The VPS account therefore needs write permission on the destination, permission to run `sudo -n systemctl restart crop-price-api.service` without an interactive password, and `rsync` installed. The server virtual environment must exist; the workflow installs its requirements on each deployment.

The sync removes files absent from the new commit. It preserves the server's `.env`, virtual environments, SQLite database, files in `datasets/raw/` and `datasets/processed/`, and collected Django static files. The generated `frontend/dist/` from the current commit is deployed. On success, `.deployed-commit` records the deployed SHA.

The workflow obtains the SSH host key with `ssh-keyscan` for each run. For stronger host verification, pin the VPS host key in a repository secret and use it to populate `known_hosts` instead of scanning at deploy time.
