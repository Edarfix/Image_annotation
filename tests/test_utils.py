from ovannot.utils.io import atomic_write_text, read_json, write_json


def test_atomic_write_creates_parents_and_leaves_no_temp_file(tmp_path):
    target = tmp_path / "a" / "b" / "out.json"
    write_json(target, {"x": 1})
    atomic_write_text(target, '{"x": 2}')
    assert read_json(target) == {"x": 2}
    assert [p.name for p in target.parent.iterdir()] == ["out.json"]


def test_atomic_writes_follow_the_umask(tmp_path):
    import os
    import stat

    write_json(tmp_path / "m.json", {"x": 1})
    mode = stat.S_IMODE((tmp_path / "m.json").stat().st_mode)
    umask = os.umask(0)
    os.umask(umask)
    assert mode == 0o666 & ~umask  # not mkstemp's 0600: results are shared with the group
