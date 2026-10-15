# Public Actions policy

Android APK builds are resource intensive and **manual only** via `workflow_dispatch` on `main`; no PR, tag or feature-branch builds. Lightweight hosted checks on scoped `push` to `main` may be added after a documented cost/benefit review. Every job must check `github.ref == 'refs/heads/main'`. Preserve release publishing confirmations, secrets and permissions. AI agents must validate locally before merging and inspect real Actions logs.
