#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# WSL2 (Ubuntu) Bootstrap Script for Autonomous CO2 Capture Discovery Agent
# Usage:
#   bash scripts/setup_wsl_env.sh [/path/to/orca_6_*.tar.xz]
# ==============================================================================

ORCA_ARCHIVE="${1:-}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MINIFORGE_DIR="${HOME}/miniforge3"
ORCA_INSTALL_DIR="${HOME}/software/orca"

echo "=== [1/6] Checking system packages ==="
sudo apt-get update -y
sudo apt-get install -y curl wget git build-essential xz-utils libgomp1 ca-certificates

echo "=== [2/6] Installing Miniforge (if absent) ==="
if [ ! -d "${MINIFORGE_DIR}" ]; then
    curl -fsSL -o /tmp/Miniforge3.sh \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash /tmp/Miniforge3.sh -b -p "${MINIFORGE_DIR}"
    rm -f /tmp/Miniforge3.sh
fi

# shellcheck disable=SC1091
source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"
# shellcheck disable=SC1091
source "${MINIFORGE_DIR}/etc/profile.d/mamba.sh" || true

echo "=== [3/6] Creating/updating 'co2-capture' conda environment ==="
if conda env list | grep -qE "^co2-capture\s"; then
    mamba env update -n co2-capture -f "${REPO_ROOT}/environment.yml" --prune
else
    mamba env create -f "${REPO_ROOT}/environment.yml"
fi

conda activate co2-capture
pip install --no-deps -e "${REPO_ROOT}"

echo "=== [4/6] Installing ORCA 6 (if archive provided) ==="
if [ -n "${ORCA_ARCHIVE}" ]; then
    if [ ! -f "${ORCA_ARCHIVE}" ]; then
        echo "ERROR: ORCA archive not found at: ${ORCA_ARCHIVE}" >&2
        exit 1
    fi
    mkdir -p "${HOME}/software"
    rm -rf "${ORCA_INSTALL_DIR}"
    TMP_EXTRACT="$(mktemp -d)"
    tar -xf "${ORCA_ARCHIVE}" -C "${TMP_EXTRACT}"
    EXTRACTED_SUBDIR="$(find "${TMP_EXTRACT}" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    if [ -n "${EXTRACTED_SUBDIR}" ]; then
        mv "${EXTRACTED_SUBDIR}" "${ORCA_INSTALL_DIR}"
    else
        mkdir -p "${ORCA_INSTALL_DIR}"
        mv "${TMP_EXTRACT}"/* "${ORCA_INSTALL_DIR}/"
    fi
    rmdir "${TMP_EXTRACT}" 2>/dev/null || true

    if ! grep -q "software/orca" "${HOME}/.bashrc"; then
        {
            echo ""
            echo "# ORCA 6 quantum chemistry"
            echo "export ORCA_DIR=\"${ORCA_INSTALL_DIR}\""
            echo "export PATH=\"\${ORCA_DIR}:\${PATH}\""
            echo "export LD_LIBRARY_PATH=\"\${ORCA_DIR}:\${LD_LIBRARY_PATH:-}\""
        } >> "${HOME}/.bashrc"
    fi
    export PATH="${ORCA_INSTALL_DIR}:${PATH}"
    export LD_LIBRARY_PATH="${ORCA_INSTALL_DIR}:${LD_LIBRARY_PATH:-}"
    echo "ORCA installed to ${ORCA_INSTALL_DIR}"
else
    echo "No ORCA archive argument supplied. Skipping ORCA extraction."
    echo "Download ORCA 6 Linux x86-64 from https://orcaforum.kofo.mpg.de and re-run:"
    echo "  bash scripts/setup_wsl_env.sh /mnt/c/Users/<You>/Downloads/orca_6_*.tar.xz"
fi

echo "=== [5/6] Installing Frontend Dependencies (Node.js) ==="
if command -v npm >/dev/null 2>&1; then
    (cd "${REPO_ROOT}/frontend" && npm install && npm run build)
else
    echo "Node.js/npm not found in WSL2; install Node 20 LTS or build frontend from Windows."
fi

echo "=== [6/6] Running Environment Doctor ==="
co2-agent doctor || true
echo "Bootstrap complete! Activate with: conda activate co2-capture"
