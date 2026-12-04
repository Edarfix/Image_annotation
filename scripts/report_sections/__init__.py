"""Sections of REPORT_FULL written by separate workstreams (2026-12-02 multi-agent round).

Each module exposes ``cells() -> list`` (nbformat cells built with ``cells.M`` / ``cells.C``).
Only ``scripts/build_report.py`` (owned by the writing workstream) decides where they go.
Owners: ``standard.py`` = standard pipeline (A1), ``agents.py`` = 0-shot / 1-shot agents (A3),
``builder.py`` = 10-shot pipeline-builder agent (A2). A module never edits another one.
"""
