#!/usr/bin/env python3
"""CPU-only audit of published episode outcomes, paired results and local links.

Uses only the Python standard library. It does not reconstruct simulator
success predicates, inspect private trajectories or execute archived runners.
"""
import ast
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts/results"

def read(path):
    return json.loads(path.read_text())

def outcomes(folder, pattern="T*/episodes.json"):
    rows = {}
    for file in sorted(folder.glob(pattern)):
        for row in read(file):
            key = (row["task"], row["seed"])
            assert key not in rows, (file, key, "duplicate episode")
            assert type(row["success"]) is bool, (file, key)
            rows[key] = row["success"]
    assert rows, (folder, pattern, "no episode summaries")
    return rows

def totals(rows):
    return {"episodes": len(rows), "successes": sum(rows.values())}

def paired(left, right):
    assert left.keys() == right.keys(), "paired task/seed mismatch"
    fs = sum(not left[k] and right[k] for k in left)
    sf = sum(left[k] and not right[k] for k in left)
    n = fs + sf
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fs, sf) + 1)) / 2**n) if n else 1.0
    return dict(episodes=len(left), control_successes=sum(left.values()),
                candidate_successes=sum(right.values()), failure_to_success=fs,
                success_to_failure=sf, mcnemar_exact_two_sided_p=p)

class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k, v in attrs if k in ("href", "src") and v)

def local_links(file):
    content = file.read_text()
    if file.suffix == ".html":
        parser = LinkParser(); parser.feed(content); return parser.links
    # Repository Markdown uses ordinary inline links; code examples are removed.
    content = re.sub(r"```.*?```", "", content, flags=re.S)
    return [m.group(1) for m in re.finditer(r"\]\(([^)]+)\)", content)]

def main():
    base = outcomes(RESULTS / "baseline")
    assert totals(base) == {"episodes": 500, "successes": 274}
    aggregate = read(RESULTS / "baseline/results.json")
    for row in aggregate["tasks"]:
        selected = {k: v for k, v in base.items() if k[0] == row["task"]}
        assert totals(selected) == {"episodes": row["episodes"], "successes": row["successes"]}
        assert set(k[1] for k in selected) == set(range(100000, 100050))
    report = {"baseline": totals(base)}
    action = outcomes(RESULTS / "action10")
    assert totals(action) == {"episodes": 250, "successes": 125}
    report["action10"] = paired({k: base[k] for k in action}, action)
    assert report["action10"]["control_successes"] == 126
    assert report["action10"]["failure_to_success"] == 43
    assert report["action10"]["success_to_failure"] == 44
    mix = outcomes(RESULTS / "recovery_mix")
    assert totals(mix) == {"episodes": 250, "successes": 101}
    assert all(200000 <= k[1] <= 200024 for k in mix)
    report["recovery_mix"] = totals(mix)
    incomplete = outcomes(RESULTS / "recovery_finetune_incomplete")
    assert totals(incomplete) == {"episodes": 103, "successes": 7}
    report["recovery_finetune"] = {**totals(incomplete), "status": "cancelled; incomplete; not a final success rate"}
    for name in ("slew", "observer", "gt_pose"):
        folder = RESULTS / name
        if name == "slew":
            right = outcomes(folder); left = {k: base[k] for k in right}
        else:
            left = outcomes(folder / "control/eval")
            right = outcomes(folder / "candidate/eval")
        assert len(right) == 75
        assert set(k[0] for k in right) == {"T1", "T3", "T7"}
        assert all(100000 <= k[1] <= 100024 for k in right)
        measured = paired(left, right)
        saved = read(folder / "analysis/comparison.json")["combined"]["paired"]
        for key, value in measured.items():
            other = saved.get(key, saved.get("baseline_successes") if key == "control_successes" else None)
            assert other is not None and math.isclose(value, other, abs_tol=1e-12), (name, key, value, other)
        report[name] = measured
    # Joint-delta publication: derive both comparisons from archived outcomes.
    delta_rows = []
    summary_entries = {r["id"]: r for r in read(RESULTS / "experiment_summary.json")["experiments"]}
    identity = read(ROOT / "artifacts/configs/joint_delta/joint_delta_manifest.json")
    assert identity["completed_steps"] == 25000 and identity["training_mode"] == "official"
    assert identity["dataset_episodes"] == 500 and identity["dataset_frames"] == 188315
    for name, steps in (("joint_delta", 50), ("joint_delta_action15", 15)):
        folder = RESULTS / name
        right = outcomes(folder / "eval")
        assert len(right) == 250 and set(k[0] for k in right) == {f"T{i}" for i in range(1, 11)}
        assert all(100000 <= k[1] <= 100024 for k in right)
        left = {k: base[k] for k in right} if steps == 50 else delta_rows[0]
        measured = paired(left, right)
        comparison = read(folder / "analysis/comparison.json")
        assert comparison["status"] == "complete"
        saved = comparison["combined"]
        for key, value in measured.items():
            other = saved.get("baseline_successes") if key == "control_successes" else saved[key]
            assert math.isclose(value, other, abs_tol=1e-12), (name, key)
        entry = summary_entries[name]
        assert entry["episodes"] == 250 and entry["successes"] == sum(right.values())
        assert entry["model_sha256"] == identity["model_sha256"] and entry["n_action_steps"] == steps
        for task in {k[0] for k in right}:
            sub = folder / "eval" / task
            task_rows = read(sub / "episodes.json")
            task_summary = read(sub / "summary.json")
            metadata = read(sub / "run_metadata.json")
            assert [r["seed"] for r in task_rows] == list(range(100000, 100025))
            assert task_summary["complete"] and task_summary["episodes"] == 25
            assert task_summary["successes"] == sum(r["success"] for r in task_rows)
            assert task_summary["n_action_steps"] == metadata["n_action_steps"] == steps
            assert task_summary["chunk_size"] == metadata["chunk_size"] == 50
            assert task_summary["joint_delta_metadata"] == metadata
            assert metadata["model_sha256"] == identity["model_sha256"]
            assert metadata["stats_sha256"] == identity["stats_sha256"]
            assert metadata["processor_sha256"] == identity["processor_sha256"]
            assert metadata["policy_config_sha256"] == identity["config_sha256"]
            assert metadata["training_config_sha256"] == identity["training_config_sha256"]
            assert all(r["n_action_steps"] == steps and r["chunk_size"] == 50 for r in task_rows)
        if steps == 15:
            context = paired({k: base[k] for k in right}, right)
            for key, value in context.items():
                field = "baseline_successes" if key == "control_successes" else key
                assert math.isclose(value, comparison["absolute_baseline_context"][field], abs_tol=1e-12)
        delta_rows.append(right); report[name] = measured
    for name, field in (("config.json", "config_sha256"), ("train_config.json", "training_config_sha256"),
                        ("joint_delta_stats.json", "stats_sha256")):
        assert hashlib.sha256((ROOT / "artifacts/configs/joint_delta" / name).read_bytes()).hexdigest() == identity[field]
    # Every evidence file copied to the publication is checked against its manifest.
    copies = read(ROOT / "artifacts/provenance/copied_files.json")["files"]
    for row in copies:
        path = ROOT / row["published"]
        assert path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], path
    python_count = 0
    for file in ROOT.rglob("*.py"):
        if ".git" in file.parts: continue
        ast.parse(file.read_text(), filename=str(file)); python_count += 1
    link_count = 0
    for file in list(ROOT.rglob("*.md")) + list((ROOT / "reports").rglob("*.html")):
        for link in local_links(file):
            if link.startswith(("#", "data:", "mailto:", "javascript:")) or "${" in link: continue
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc: continue
            target = (file.parent / unquote(parsed.path)).resolve()
            assert target.is_relative_to(ROOT), (file, link, "outside repository")
            assert target.exists(), (file, link, "missing link")
            link_count += 1
    sha_file = ROOT / "artifacts/provenance/files.sha256"
    sha_count = 0
    if sha_file.exists():
        for line in sha_file.read_text().splitlines():
            expected, relative = line.split("  ", 1)
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
            sha_count += 1
    report["checks"] = dict(copied_files=len(copies), python_syntax_files=python_count,
                            local_links=link_count, release_hashes=sha_count,
                            simulator_rerun=False, status="PASS")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
