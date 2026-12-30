# DigitalOcean App Platform API deployment

This repository deploys the Turco M4/M5/M6 FastAPI service as a single App
Platform service named `api`. It serves the static model explainer at `/` alongside the
API. There is no separate static-site, worker, or job component.

The runtime image downloads this immutable model bundle from DigitalOcean Spaces
when a container starts:

- Space: `turco-applied-poetics` (`nyc3`)
- Model: `m6-form-tags-v2`
- Object: `development/dist/form-model-m6-tags-v2.tar.gz`
- SHA-256: `983cc759fc8dbce63ff6f9b6a92fb6300886ddb30f8c86f3af6d73773941f3d1`
- Training run: `20261230T140554Z-3a20b9148ba3`
- Manifest format: `turco-multi-label-tag-model-1.0.0`
- Inference envelope: maximum 1,024 tokens and 16 options

The loader verifies the archive checksum before extraction. Model weights and
Space credentials are not stored in Git or in the runtime image.

## Create or update the app

Push this repository to `AppliedPoetics/turco.appliedpoetics.org` on `main`, then
run with the credentials available in the environment:

```bash
python3 scripts/deploy_digitalocean.py
```

The script reads `.do/app.json` and authenticates with `DIGITALOCEAN_API_KEY`.
It injects plaintext `DO_TURCO_ACCESS` and `DO_TURCO_SECRET` environment values
when supplied; for an existing app, it otherwise reuses their current encrypted
values. Set `DIGITALOCEAN_APP_ID` to update that specific existing app; without
it, the script looks up an app by the spec name before creating one. The app uses
DigitalOcean's generic public-Git source integration. Use this script when
changing the app specification or performing a manual rollout. Existing apps are
deployed with `force_build: true` so App Platform pulls the current commit rather
than a cached earlier revision. Add `--wait` to wait for the rollout to become
active.

## Continuous deployment

Every push to `main` runs `.github/workflows/container.yml`. After the API image
is built and published successfully, the workflow's `deploy` job runs
`python3 scripts/deploy_digitalocean.py --wait`. A manual `workflow_dispatch`
run follows the same publish-then-deploy path. The `--wait` flag makes the job
wait for App Platform to finish, and deployment requests are serialized by the
workflow's existing `main` concurrency group.

The job authenticates with the repository's `DIGITALOCEAN_API_KEY` Actions
secret and targets the app identified by the workflow's `DIGITALOCEAN_APP_ID`.
It applies the checked-in app spec, retrieving the complete current app record
to reuse its encrypted model Space credentials, then creates a forced deployment. Optional `DO_TURCO_ACCESS` and `DO_TURCO_SECRET` Actions secrets can
override those reused values when rotating credentials or if the API redacts
them.

The app uses a dedicated 4 vCPU / 16 GiB instance and listens on port 8000. The
health check allows two minutes before its first probe, then retries for another
two minutes if the model is still downloading or loading.

## API

- `GET /health` — readiness, model run ID, device, and calibration temperatures
- `GET /version` — immutable model manifest and artifact hashes
- `POST /v1/predict` — typed poetry questions with probabilities
- `POST /v1/propose` — M5 form proposals with structural evidence

See `docs/deployment.md` for prediction and proposal request examples.

The current default ingress is
`https://turco-applied-poetics-dqzu3.ondigitalocean.app`. The configured custom
hostname is `turco.appliedpoetics.org`. Because the public DNS zone is managed
outside DigitalOcean, create a CNAME there from `turco` to
`turco-applied-poetics-dqzu3.ondigitalocean.app` and allow App Platform to
complete certificate provisioning.

## GitHub Container Registry

`.github/workflows/container.yml` builds the same API image for `linux/amd64` on
pushes to `main` and on manual workflow runs. It publishes both tags below using
the workflow token's `packages: write` permission:

- `ghcr.io/appliedpoetics/turco-api:latest`
- `ghcr.io/appliedpoetics/turco-api:<full-commit-sha>`

Build layers are cached with GitHub Actions Cache. The workflow logs the immutable
image digest in its job summary. Model weights remain external to the image and
are downloaded and verified only when the container starts.
