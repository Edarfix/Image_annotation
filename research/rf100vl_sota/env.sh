# Source on the login node (x86_64) before CPU-side scripts: uv x86 binary + separate venv.
export PATH=/lustre/work/pdl16831/udlf0da1f/.uv-x86:$PATH
export UV_CACHE_DIR=/lustre/work/pdl16831/udlf0da1f/.cache/uv UV_PROJECT_ENVIRONMENT=.venv-x86
unset VIRTUAL_ENV
export OVANNOT_DATA=/lustre/work/pdl16831/udlf0da1f/Image_annotation/data
P=/lustre/work/pdl16831/udlf0da1f/Image_annotation/cache/sota/proposals
