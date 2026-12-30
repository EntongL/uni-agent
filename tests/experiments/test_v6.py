"""No installed torch, model service or NPU needed for these protocol tests."""
import ast
from collections import Counter

import pytest

from experiments.v6 import protocol as p
from experiments.v6 import run as driver
from experiments.v6.report import outcome, summarize


def test_domain_and_pairing():
    jobs = p.schedule()
    assert len({j["id"] for j in jobs}) == 96
    assert len(p.SPECS) == 12
    assert set(Counter(s[0] for s in p.SPECS.values()).values()) == {2}
    for a, b in zip(jobs[::2], jobs[1::2]):
        assert (a["op"], a["rep"]) == (b["op"], b["rep"])
        assert {a["arm"], b["arm"]} == {"G0", "G1"}
    for op in p.SPECS:
        assert sum(j["op"] == op and j["arm"] == "G0" for j in jobs[::2]) == 2
        assert p.prompt(op, "G1").startswith(p.prompt(op, "G0") + "\n")
        src, size = p.public(op)
        a, b = p.points(op, "a"), p.points(op, "b")
        assert a[0]["size"] == size and len({x["size"] for x in a}) == 11
        assert [x["size"] for x in a[5:]] != [x["size"] for x in b[5:]]
        for x in a:
            changed = p.reference(op, x)
            def static_part(s):
                return [ast.dump(n) for n in ast.parse(s).body if getattr(n, "name", "") != "get_inputs"]
            assert static_part(changed) == static_part(src)
            assert all(0 < v <= 8192 for shape in p.dimensions(op, x["size"]) for v in shape)


def test_verdict():
    raw = {"status": "completed", "compiled": True, "correctness": True}
    assert driver.classify(raw) == "pass"
    assert driver.classify(dict(raw, decoy_kernel=True)) == "fail"
    assert driver.classify(dict(raw, status="failed")) == "unknown"
    assert driver.classify(dict(raw, error_code="WORKER_TIMEOUT")) == "unknown"
    assert driver.classify(dict(raw, metadata={"case_summary": {"failed_cases": 1}})) == "fail"
    assert driver.classify({"status": "completed"}) == "unknown"


def test_cli_protocol(monkeypatch, tmp_path):
    def fake_cli(cmd, **options):
        assert cmd[cmd.index("--tools") + 1] == "Read,Write"
        assert cmd[cmd.index("--effort") + 1] == "xhigh"
        assert options["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000"
        assert options["cwd"] == tmp_path
        return driver.subprocess.CompletedProcess(cmd, 1, '{"subtype":"error_max_turns","is_error":true}')

    monkeypatch.setenv("V6_POLICY_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setattr(driver.subprocess, "run", fake_cli)
    info = driver.generate(tmp_path, p.prompt("relu", "G0"))
    assert info["turn_limit"] and info["usage"]["input_tokens"] is None


def test_mock_pipeline(tmp_path, monkeypatch):
    run = tmp_path / "trial"
    seen = []
    calls = []
    monkeypatch.setattr(driver, "check_cpu", lambda x: None)
    monkeypatch.setattr(driver, "check_services", lambda x: None)

    def agent(folder, text):
        seen.append(text)
        assert (folder / "reference.py").is_file()
        assert not (folder / "inputs.json").exists()
        (folder / "kernel_code.py").write_text("synthetic", encoding="utf-8")
        return dict(wall_s=1, usage=dict(input_tokens=5, output_tokens=2), prompt_sha=p.digest(text))

    def evaluate(src, code):
        calls.append(code)
        return dict(status="completed", compiled=True, correctness="v + 1.0" not in code and len(calls) != 3,
                    decoy_kernel=False, speedup=1.5, _wall_s=1)

    monkeypatch.setattr(driver, "generate", agent)
    monkeypatch.setattr(driver, "evaluate", evaluate)
    driver.prepare(run)
    with pytest.raises(RuntimeError):
        driver.run_stage(run, "generate", 100)
    driver.run_stage(run, "smoke", 100)
    driver.run_stage(run, "smoke", 100)
    assert len(seen) == 3 and "failed" in seen[1]
    driver.run_stage(run, "generate", 100)
    assert len(seen) == 97
    assert len(calls) == 99
    driver.run_stage(run, "evaluate", 100)
    assert len(calls) == 99 + 2 + 96 * 11
    driver.run_stage(run, "evaluate", 100)
    assert len(calls) == 99 + 2 + 96 * 11
    result = driver.read(run / "return/summary.json")
    assert result["arms"]["G1"]["robust"] == 48
    assert result["decision"] == "PAUSE_CORRECTNESS"
    rows = driver.read(run / "return/outcomes.json")
    assert all("seed" not in t and "size" not in t for r in rows for t in r["tests"])
    for r in rows:
        if r["arm"] == "G1" and r["rep"] == 0:
            r["tests"][1]["label"] = "fail"
    assert summarize(rows)["decision"] == "GO_G2"
    for r in rows:
        if r["arm"] == "G1":
            r["tests"][0]["label"] = "unknown"
    assert summarize(rows)["decision"] == "HOLD_DATA"
    assert outcome(rows[1]) == "unstable"
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    driver.write(run / "private/inputs.json", {})
    with pytest.raises(ValueError, match="Holdout"):
        driver.verify(run)


def test_disagreement_and_restart(tmp_path, monkeypatch):
    row = dict(id="slot", op="relu", code_sha=p.digest("code"))
    base = tmp_path / "private/slot"
    base.mkdir(parents=True)
    (base / "final.py").write_text("code")
    results = iter([False, True])
    monkeypatch.setattr(driver, "evaluate", lambda *args: dict(
        status="completed", compiled=True, correctness=next(results)))
    point = p.points("relu", "seed")[1]
    result = driver.measure(tmp_path, row, point)
    assert result["label"] == "unknown"
    assert driver.measure(tmp_path, row, point) == result
    (base / "final.py").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        driver.measure(tmp_path, row, point)
