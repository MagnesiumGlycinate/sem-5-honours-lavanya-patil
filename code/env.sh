# Source this before any lattice_trees job. Keeps every cache on /scratch2.
export LT=/scratch2/lavanya.patil/lattice_trees
export HF_HUB_CACHE=/scratch2/lavanya.patil/hf_cache/hub
export HF_DATASETS_CACHE=$LT/cache/hf_datasets
export PYSERINI_CACHE=$LT/cache/pyserini
export VLLM_CACHE_ROOT=$LT/cache/vllm
export TRITON_CACHE_DIR=$LT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$LT/cache/inductor
export XDG_CACHE_HOME=$LT/cache/xdg
export MPLCONFIGDIR=$LT/cache/mpl
export PIP_CACHE_DIR=/scratch2/lavanya.patil/.cache/pip
export WANDB_MODE=disabled
export WANDB_DIR=$LT/cache/wandb
export TOKENIZERS_PARALLELISM=false
export CONDA_ENVS_DIRS=/scratch2/lavanya.patil/.conda/envs
export CONDA_PKGS_DIRS=/scratch2/lavanya.patil/.conda/pkgs
