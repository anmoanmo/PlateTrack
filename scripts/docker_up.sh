#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

compose_files=(-f docker-compose.yml)
if [[ "${PLATETRACK_USE_MIRROR:-1}" != "0" ]]; then
  compose_files+=(-f docker-compose.mirror.yml)
fi

docker compose "${compose_files[@]}" up --build "$@"
