#!/bin/sh
set -eu
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
exec python -m uvicorn src.analysis.api:app --host "${FACE_HOST:-127.0.0.1}" --port 8000 --no-access-log "$@"
