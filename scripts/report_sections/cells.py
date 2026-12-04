"""Markdown / code cell helpers shared by the report sections (same as build_report.M / .C)."""

from __future__ import annotations

import nbformat


def M(text: str):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def C(code: str):
    return nbformat.v4.new_code_cell(code.strip("\n"))
