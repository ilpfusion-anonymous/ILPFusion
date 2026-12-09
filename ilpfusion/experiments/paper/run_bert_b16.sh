#!/usr/bin/env bash
exec "${PYTHON:-python3}" -m ilpfusion.experiments.run_paper "$@" --model bert --batch 16
