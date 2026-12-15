#!/usr/bin/env bash
# Create the virtual environment, install requirements and the project package.
# Usage: source setup.sh   (so the venv stays activated in your shell)

set -e

VENV_DIR=".venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR ..."
    python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install .

echo "Setup complete. Virtual environment is active: $VIRTUAL_ENV"
