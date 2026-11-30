# Source on the login node (x86_64) before any CPU-side command (recipes, evaluation, leaderboard,
# report): x86 uv binary and caches from the workspace, the x86 tooling venv .venv-x86 activated.
#   source scripts/env.sh
_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_WD=$(dirname "$_REPO")
export PATH=$_WD/.uv-x86:$PATH
export UV_CACHE_DIR=$_WD/.cache/uv UV_PROJECT_ENVIRONMENT=.venv-x86
export OVANNOT_DATA=${OVANNOT_DATA:-$_REPO/data}
unset VIRTUAL_ENV
source "$_REPO/.venv-x86/bin/activate"
unset _REPO _WD
