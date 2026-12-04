"""RF100-VL pipeline code on synthetic data: fusion, verifier re-scoring, the recipe runner, and
the consistency of the recipes, the leaderboard spec and the stored results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from ovannot.rf100vl import common, recipe
from ovannot.rf100vl.fusion import fuse_dirs, fuse_image, wbf
from ovannot.rf100vl.rescore import rescore

ROOT = Path(__file__).resolve().parents[1]
RECIPES = sorted(p.parent.name for p in (ROOT / "configs" / "pipelines").glob("*/recipe.yaml"))


def rec(boxes, scores, labels, iid="test/1"):
    return {"image_id": iid, "boxes": boxes, "scores": scores, "labels": labels}


def test_wbf_merges_overlapping_boxes_and_averages_over_sources():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 12], [50, 50, 60, 60]], float)
    scores = np.array([0.8, 0.4, 0.6])
    src = np.array([0, 1, 0])
    fused, s = wbf(boxes, scores, src, np.array([1.0, 1.0]), 2, iou_thr=0.7)
    assert len(fused) == 2
    # cluster 1: both sources agree -> (0.8 + 0.4) / 2; box = score-weighted mean
    np.testing.assert_allclose(s[0], 0.6)
    np.testing.assert_allclose(fused[0], [0, 0, 10, (10 * 0.8 + 12 * 0.4) / 1.2])
    # cluster 2: one source only -> its score is halved
    np.testing.assert_allclose(s[1], 0.3)


def test_fuse_image_keeps_classes_apart_and_applies_weights():
    a = rec([[0, 0, 10, 10]], [0.9], [0])
    b = rec([[0, 0, 10, 10]], [0.9], [1])  # same place, other class: never merged
    out = fuse_image([a, b], np.array([5.0, 1.0]), "wbf", 0.7, 500)
    assert sorted(out["labels"]) == [0, 1]
    assert out["scores"] == sorted(out["scores"], reverse=True)
    np.testing.assert_allclose(out["scores"], [0.9 * 5 / 6, 0.9 / 6], atol=1e-5)


def test_rescore_geometric_mix_and_p_rest():
    pred = {"test/1": rec([[0, 0, 1, 1], [2, 2, 3, 3]], [0.5, 0.4], [0, 0])}
    ver = {"test/1": {"p_yes": [0.0]}}  # only the top box was verified
    out = rescore(pred, ver, alpha=0.25, p_rest=0.05)["test/1"]
    s_unverified = 0.4**0.75 * 0.05**0.25
    assert out["scores"] == [pytest.approx(s_unverified), 0.0]
    assert out["boxes"][0] == [2, 2, 3, 3]  # re-sorted by the new score


@pytest.mark.parametrize("pid", RECIPES)
def test_recipe_is_consistent(pid):
    r = recipe.load_recipe(pid)
    assert r["id"] == pid
    assert {"title", "setting", "flavour"} <= set(r)
    steps = recipe.expand(r)
    assert steps, "a recipe has at least one step (its own or included)"
    made = set()
    for step in steps:
        ((kind, a),) = step.items()
        if kind == "evaluate" and a.get("expect"):
            assert (common.METRICS / a["expect"]).exists(), a["expect"]
        if kind == "fuse":
            assert all(":" in s for s in a["src"]), "fuse sources are DIR:WEIGHT"
            made.add(a["out"])
    readme = (ROOT / "configs" / "pipelines" / pid / "README.md").read_text()
    assert "<!-- BEGIN results" in readme and "<!-- END results -->" in readme
    assert "```mermaid" in readme


def test_leaderboard_rows_point_to_results_and_pipelines():
    spec = yaml.safe_load((ROOT / "results/leaderboard.yaml").read_text())
    for sec in spec["sections"]:
        for row in sec["rows"]:
            assert (common.METRICS / row["result"]).exists(), row["result"]
            folder, _, variant = row["pipeline"].partition(":")
            d = ROOT / "configs" / "pipelines" / folder
            assert (d / "recipe.yaml").exists() or (d / "variants.yaml").exists(), row["pipeline"]
            if variant:
                from ovannot.rf100vl.recipe import load_variants  # + variants_archive.yaml

                assert variant in load_variants(d), row["pipeline"]


@pytest.mark.parametrize("split", ["test", "valid"])
def test_fusion_variants_compile(split):
    """Every variant of p10_fusion (and of its archive) compiles (sources, nesting, judge); its
    results files exist."""
    from ovannot.rf100vl.recipe import load_variants

    folder = ROOT / "configs" / "pipelines" / "p10_fusion"
    variants = load_variants(folder)
    ok = 0
    for name, v in variants.items():
        try:
            steps = recipe.FusionPlan(folder, split).compile([name])
        except ValueError:  # a source without a cache for this split (e.g. mt5-only on dev)
            continue
        ok += 1
        for step in steps:
            ((kind, a),) = step.items()
            if kind == "fuse":
                assert all(":" in s for s in a["src"])
            if kind == "evaluate" and a.get("expect"):
                assert (common.METRICS / a["expect"]).exists(), (name, a["expect"])
        for f in v.get("eval", {}).values():
            if f and split == "test":
                assert (common.METRICS / f).exists(), (name, f)
    assert ok > 10


def test_recipe_runner_end_to_end(tmp_path, monkeypatch):
    """fuse -> evaluate on a one-image synthetic dataset, outputs under --work."""
    data, cache, metrics = tmp_path / "data", tmp_path / "cache", tmp_path / "metrics"
    ds = data / "rf100vl" / "toy" / "test"
    ds.mkdir(parents=True)
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 0, "name": "dot"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 0,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "iscrowd": 0,
            }
        ],
    }
    (ds / "_annotations.coco.json").write_text(json.dumps(coco))
    for name, box in [("a", [10, 10, 30, 30]), ("b", [10, 10, 30, 30])]:
        common.write_predictions(
            cache / "proposals" / name / "toy" / "test.jsonl", [rec([box], [0.9], [0])]
        )
    metrics.mkdir()
    (metrics / "toy_all_test.json").write_text(json.dumps({"summary": {"mAP": 100.0}}))
    r = {
        "id": "toy",
        "title": "toy",
        "setting": "zero_shot",
        "flavour": "test",
        "steps": [
            {"fuse": {"out": "fused/ab", "iou": 0.7, "src": ["proposals/a:1", "proposals/b:1"]}},
            {"evaluate": {"pred": "fused/ab", "expect": "toy_all_test.json"}},
        ],
    }
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(r))
    monkeypatch.setenv("OVANNOT_DATA", str(data))
    monkeypatch.setattr(common, "CACHE", cache)
    monkeypatch.setattr(common, "METRICS", metrics)
    monkeypatch.setattr(common, "dataset_list", lambda spec: ["toy"])
    import ovannot.rf100vl.evaluate as ev

    monkeypatch.setattr(ev, "domains", lambda: {"toy": "Misc"})
    monkeypatch.setattr(ev, "group", lambda name: [])
    work = tmp_path / "work"
    code = recipe.main([str(tmp_path / "recipe.yaml"), "--work", str(work), "--check"])
    assert code == 0
    assert (work / "fused/ab/toy/test.jsonl").exists()
    assert not (cache / "fused").exists(), "--work never writes into the cache"
    out = common.read_predictions(work / "fused/ab/toy/test.jsonl")["test/1"]
    assert len(out["boxes"]) == 1  # the two sources' boxes were merged
    (metrics / "toy_all_test.json").write_text(json.dumps({"summary": {"mAP": 50.0}}))
    assert recipe.main([str(tmp_path / "recipe.yaml"), "--work", str(work), "--check"]) == 1


def test_fuse_dirs_skips_datasets_missing_from_a_source(tmp_path):
    common.write_predictions(tmp_path / "a" / "x" / "test.jsonl", [rec([[0, 0, 1, 1]], [1.0], [0])])
    done = fuse_dirs([(tmp_path / "a", 1.0), (tmp_path / "b", 1.0)], tmp_path / "o", "test", ["x"])
    assert done == [] and not (tmp_path / "o").exists()
