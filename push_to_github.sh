#!/usr/bin/env bash
# Usage: ./push_to_github.sh <repo-name>      (needs git; uses GitHub CLI `gh` if installed)
set -e
REPO=${1:-adaptive-traffic-ai}
[ -d .git ] || git init -b main
git add -A
git commit -m "Adaptive Traffic AI: RL signal control with LSTM demand forecasting" || true
if command -v gh >/dev/null; then
  gh repo create "$REPO" --public --source=. --remote=origin --push
else
  echo "No GitHub CLI. Create an empty repo named $REPO on github.com, then run:"
  echo "  git remote add origin https://github.com/<your-username>/$REPO.git && git push -u origin main"
fi
