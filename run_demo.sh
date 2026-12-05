#!/usr/bin/env bash
set -e
python scripts/create_demo_catalog.py
python -m scripts.index_demo
