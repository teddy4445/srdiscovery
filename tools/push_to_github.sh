#!/usr/bin/env bash
# Publish this repository to GitHub. Run it yourself from the repository root:
#
#   tools/push_to_github.sh git@github.com:<owner>/sr-ecosystem.git      # SSH
#   tools/push_to_github.sh https://github.com/<owner>/sr-ecosystem.git  # HTTPS + gh auth
#
# The script never stores credentials. It refuses to push a dirty tree, runs the
# fast pre-push checks (lint, tests, golden smoke values), then pushes `main` and
# the version tag. Create the empty GitHub repository first (no README/licence),
# or run: gh repo create <owner>/sr-ecosystem --public --source . --remote origin
set -euo pipefail

url="${1:-}"
if [[ -z "$url" ]]; then
  echo "usage: $0 <git remote url>" >&2
  exit 2
fi
cd "$(git rev-parse --show-toplevel)"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "working tree is not clean; commit or stash first" >&2
  exit 1
fi

echo "== pre-push checks"
uv sync --all-packages --extra dev --locked
uv run ruff check .
uv run mypy
uv run pytest -q tests
uv run pytest -q benchmarks/tests
uv run srbench verify-smoke --strict --output runs/verify-smoke

echo "== remote"
if git remote get-url origin >/dev/null 2>&1; then
  current="$(git remote get-url origin)"
  if [[ "$current" != "$url" ]]; then
    echo "origin is $current; expected $url (fix with: git remote set-url origin $url)" >&2
    exit 1
  fi
else
  git remote add origin "$url"
fi

git branch -M main
version="$(uv run python -c 'import srdiscovery; print(srdiscovery.__version__)')"
echo "== pushing main (package version $version)"
git push -u origin main
if [[ "$version" != *dev* ]]; then
  git tag -a "v$version" -m "srdiscovery $version" 2>/dev/null || true
  git push origin "v$version"
fi
echo "done. Next: check the Actions tab (core, integrations, reproduce) and follow docs/development/release_checklist.md"
