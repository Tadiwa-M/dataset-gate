"""The model may suggest check settings; only a person can change them."""
import json

import pytest
from PIL import Image

from dsgate import agent


@pytest.fixture
def clean(tmp_path, monkeypatch):
    (tmp_path / "rules.yaml").write_text("{}\n")
    monkeypatch.setenv("AGENT_RULES", str(tmp_path / "rules.yaml"))
    root = tmp_path / "data"
    rows = ["frame,capture_time"]
    for k, split in enumerate(("train", "val")):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(3):
            stem = f"f{k}{i}"
            Image.effect_noise((64, 64), 90).convert("RGB").save(root / "images" / split / f"{stem}.jpg")
            (root / "labels" / split / f"{stem}.txt").write_text("0 0.5 0.5 0.3 0.3")
            rows.append(f"{stem},2026-01-01 {8 + k}:0{i}:00")       # the splits are an hour apart
    (root / "data.yaml").write_text("names: [cow]")
    (root / "m.csv").write_text("\n".join(rows))
    return root


def run(root, monkeypatch, args, **kw):
    """An agent whose model calls run_checks once with these arguments, then explains."""
    turns = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_checks", "arguments": args}}]},
             {"role": "assistant", "content": "All checks PASS."}]
    monkeypatch.setattr(agent, "_chat", lambda *a, **k: turns.pop(0))
    return agent.run_agent(str(root), verbose=False, on_event=lambda e: None, manifest=str(root / "m.csv"), **kw)


@pytest.mark.parametrize("args", [{"time_gap_s": 7200}, {"time_gap_s": 1}, {"frame_regex": ".*"}, {"frame_regex": "("},
                                  {"gps_radius_m": 9e9}, {"time_gap_s": "a lot"}])
def test_the_models_settings_never_reach_a_check(clean, monkeypatch, args):
    r = run(clean, monkeypatch, args)
    assert r["verdict"].startswith("PASSED") and list(r["suggestions"]) == list(args)
    assert "not used" in (clean / "_dsgate/agent_report.md").read_text(encoding="utf-8")


def test_a_persons_settings_do(clean, monkeypatch):
    assert run(clean, monkeypatch, {}, time_gap_s=7200)["verdict"] == "BLOCKED"
    assert run(clean, monkeypatch, {"time_gap_s": 60}, time_gap_s=7200)["verdict"] == "BLOCKED"
    assert run(clean, monkeypatch, {}, frame_regex=".*")["verdict"] == "BLOCKED"


def test_your_rules_can_only_widen_the_radius(clean, tmp_path, monkeypatch):
    (tmp_path / "rules.yaml").write_text(json.dumps({"split": {"gps_radius_m": 900}}))
    s = lambda r: agent.Session(clean, tmp_path, None, "cpu", gps_radius_m=r).base["gps_radius_m"]  # noqa: E731
    assert (s(None), s(400), s(2000)) == (900, 900, 2000)


def test_numbers_from_checks_that_code_ran_count_as_verified(clean, monkeypatch):
    turns = [{"role": "assistant", "content": ""}, {"role": "assistant", "content": "All PASS: 60 s gap, 4711 cows."}]
    monkeypatch.setattr(agent, "_chat", lambda *a, **k: turns.pop(0))
    r = agent.run_agent(str(clean), verbose=False, on_event=lambda e: None, manifest=str(clean / "m.csv"))
    assert r["fallback"] and r["unverified_numbers"] == ["4711"]
