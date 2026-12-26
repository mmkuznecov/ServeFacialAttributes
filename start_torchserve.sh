#!/bin/bash
set -eu
exec python -m utils.legacy serve "$@"
