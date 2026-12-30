#!/usr/bin/env bash
: "${V17_ROOT:?Set the reviewed training root}"
: "${CONDA_PREFIX:?Activate the reviewed training environment first}"
export V17_ROOT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd -- "$V17_ROOT" || return 1
