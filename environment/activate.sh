#!/usr/bin/env bash
# Queue scripts source this from the repository root. Respect an active GPU venv.
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    source .venv/bin/activate
fi
