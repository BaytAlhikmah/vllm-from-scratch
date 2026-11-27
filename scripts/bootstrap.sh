#!/usr/bin/env bash
# Sync nanovllm_from_scratch to a GPU host and optionally run setup_node.sh.
set -euo pipefail

# Require the target host and SSH port.
if [ $# -lt 2 ]; then
    cat <<'EOF' >&2
Usage:
  scripts/bootstrap.sh <user@host> <port> [--key PATH] [--sync-only] [--pull-results] [-- <setup_node.sh flags>]

Examples:
  scripts/bootstrap.sh root@64.176.52.130 40023
  scripts/bootstrap.sh root@64.176.52.130 40023 --sync-only
  scripts/bootstrap.sh root@64.176.52.130 40023 --pull-results
  scripts/bootstrap.sh root@64.176.52.130 40023 -- --skip-vllm
EOF
    exit 1
fi

HOST="$1"
PORT="$2"
shift 2

# Use ~/.ssh/gpus by default and target /workspace/nanovllm_from_scratch remotely.
SSH_KEY="${SSH_KEY:-$HOME/.ssh/gpus}"
REMOTE_DIR="/workspace/nanovllm_from_scratch"
SYNC_ONLY=0
PULL_RESULTS=0
SETUP_ARGS=()

# Parse local options and forward any arguments after -- to setup_node.sh.
while [ $# -gt 0 ]; do
    case "$1" in
        --key) SSH_KEY="$2"; shift 2 ;;
        --sync-only) SYNC_ONLY=1; shift ;;
        --pull-results) PULL_RESULTS=1; shift ;;
        --) shift; SETUP_ARGS=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SSH_ARGS=(-i "$SSH_KEY" -p "$PORT" -o StrictHostKeyChecking=accept-new)
RSYNC_SSH="$(printf '%q ' ssh "${SSH_ARGS[@]}")"

# Copy benchmark reports back from the GPU host when --pull-results is requested.
if [ "$PULL_RESULTS" -eq 1 ]; then
    mkdir -p "${REPO_DIR}/benchmarks/results"
    rsync -az -e "$RSYNC_SSH" \
        "${HOST}:${REMOTE_DIR}/benchmarks/results/" \
        "${REPO_DIR}/benchmarks/results/"
    echo "Pulled benchmarks/results/ from ${HOST}:${PORT}."
    exit 0
fi

# Push local project files to the GPU host without bytecode or git metadata.
rsync -az --exclude '__pycache__' --exclude '*.pyc' --exclude '.git' --exclude '.node_env' \
    -e "$RSYNC_SSH" \
    "${REPO_DIR}/" "${HOST}:${REMOTE_DIR}/"
echo "Synced ${REPO_DIR} -> ${HOST}:${REMOTE_DIR}"

# Run remote node setup unless --sync-only was requested.
if [ "$SYNC_ONLY" -eq 0 ]; then
    ssh "${SSH_ARGS[@]}" "$HOST" "bash ${REMOTE_DIR}/scripts/setup_node.sh ${SETUP_ARGS[*]:-}"
fi
