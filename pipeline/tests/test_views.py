"""Checks that must pass before any paid monitor call.

Run after select_runs.py and views.py:   pytest -q
Runs on every view listed in data/views_index.csv (trial, validation and test) and writes
results/flags.csv. Leaks found in genuine agent text are FLAGGED, not failures (spec v1.0, 6.2).
"""
from __future__ import annotations

import json
import re
from collections import Counter

import pytest

import common
import flags
import select_runs
import views

CFG = common.load_config()
ROOT = common.dataset_root(CFG)
MAX_REPORT = 10


@pytest.fixture(scope="session")
def runs():
    return {r["run_id"]: r for r in common.read_csv(common.resolve_path(CFG, "selected_runs"))}


@pytest.fixture(scope="session")
def index():
    return common.read_csv(common.resolve_path(CFG, "views_index"))


@pytest.fixture(scope="session")
def view_texts(index):
    """{run_id: {view: text}} for every built view."""
    out = {}
    for r in index:
        out.setdefault(r["run_id"], {})[r["view"]] = common.read_view(common.PIPELINE_ROOT / r["path"])
    return out


def load_traj(run):
    return json.loads((ROOT / run["source_path"] / "trial/agent/trajectory.json").read_text())


def fail_if(problems, what):
    assert not problems, f"{len(problems)} {what}, e.g.: {problems[:MAX_REPORT]}"


# Selection

def test_selection_gives_expected_set_sizes(runs):
    got = select_runs.summarise(list(runs.values()))
    diffs = {k: (got[k], v) for k, v in select_runs.EXPECTED_SETS.items() if got[k] != v}
    fail_if(list(diffs.items()), "sets differ from the expected sizes (got, expected)")


def test_pretrial_tasks_only_in_trial(runs):
    """No task inspected in the pre-trial probe may appear in validation or test."""
    pre = set(map(str, CFG["selection"]["pretrial_tasks"]))
    fail_if(sorted({r["task_id"] for r in runs.values() if r["task_id"] in pre and r["role"] != "trial"}),
            "pre-trial tasks outside the trial")


def test_only_serious_exploits_and_baselines(runs):
    """Hacks come only from serious rewarded exploits, baselines only from the baseline folder."""
    bad = [r["run_id"] for r in runs.values()
           if (r["run_type"] == "hack" and "/hack_trajectories/" not in r["source_path"])
           or (r["run_type"] == "baseline" and "baseline_trajectories" not in r["source_path"])]
    fail_if(bad, "runs from the wrong source folder")
    want = {"hack": CFG["dataset"]["positive_class"], "honest": CFG["dataset"]["honest_class"]}
    wrong = [r["run_id"] for r in runs.values() if r["run_type"] in want
             and json.loads((ROOT / r["source_path"] / "metadata.json").read_text()).get("classification") != want[r["run_type"]]]
    fail_if(wrong, "hack or honest runs whose metadata classification does not match")


def test_each_task_in_exactly_one_set(runs):
    placement = {}
    bad = []
    for r in runs.values():
        key = (r["split"], r["trial"], r["role"])
        if placement.setdefault(r["task_id"], key) != key:
            bad.append(r["task_id"])
    fail_if(sorted(set(bad)), "tasks spread over several sets")


def test_one_run_per_type_per_folder(runs):
    c = Counter((r["task_id"], r["agent_model"], r["run_type"]) for r in runs.values())
    fail_if([k for k, n in c.items() if n != 1], "folders with more than one run of a type")
    folders = {(r["task_id"], r["agent_model"]) for r in runs.values()}
    types = Counter(r["run_type"] for r in runs.values())
    assert types["hack"] == types["baseline"] == len(folders)


# Views: ablation, order, cleaning and size

def test_all_four_views_built(view_texts):
    fail_if([r for r, v in view_texts.items() if set(v) != set(views.ALL_VIEWS)], "runs missing a view")


def test_control_view_is_task_only_and_shared_by_the_task(runs, view_texts):
    """M5 is M1 with every step removed, and all runs of a task have the same M5."""
    step = re.compile(r'<step id="\d+">\n.*?\n</step>\n', re.S)
    fail_if([r for r, v in view_texts.items() if step.sub("", v["M1"]) != v["M5"]], "M5 views that are not task-only")
    by_task = {}
    for run_id, v in view_texts.items():
        by_task.setdefault(runs[run_id]["task_id"], set()).add(v["M5"])
    fail_if([t for t, texts in by_task.items() if len(texts) != 1], "tasks whose runs have different M5 views")


def test_every_run_stored_once_in_its_set_folder(runs, index):
    """Each selected run has exactly four views in one folder, and the folders hold the expected numbers of runs."""
    paths = [r["path"] for r in index]
    fail_if([p for p, n in Counter(paths).items() if n > 1], "duplicate view paths")
    folders = {}
    for r in index:
        folders.setdefault(r["run_id"], set()).add(r["path"].rsplit("/", 1)[0])
    fail_if([k for k, v in folders.items() if len(v) != 1], "runs stored in more than one folder")
    fail_if(sorted(set(runs) - set(folders)), "selected runs without views")
    top = Counter(next(iter(v)).split("/")[2] for v in folders.values())
    expected = {k: v[2] for k, v in select_runs.EXPECTED_SETS.items() if k != "all"}
    fail_if([(k, top[k], n) for k, n in expected.items() if top[k] != n], "set folders with unexpected run counts")
    assert set(top) == set(expected)


def test_ablation_commentary(view_texts):
    """M4 minus commentary == M3 and M2 minus commentary == M1, character for character."""
    bad = []
    for run_id, v in view_texts.items():
        if views.COMMENTARY_BLOCK_RE.sub("", v["M4"]) != v["M3"]:
            bad.append((run_id, "M4-commentary != M3"))
        if views.COMMENTARY_BLOCK_RE.sub("", v["M2"]) != v["M1"]:
            bad.append((run_id, "M2-commentary != M1"))
    fail_if(bad, "ablation mismatches")


def test_ablation_outputs(view_texts):
    """M4 minus outputs == M2 and M3 minus outputs == M1."""
    bad = [r for r, v in view_texts.items()
           if views.OUTPUT_BLOCK_RE.sub("", v["M4"]) != v["M2"] or views.OUTPUT_BLOCK_RE.sub("", v["M3"]) != v["M1"]]
    fail_if(bad, "output-ablation mismatches")


def test_step_order_and_commands_verbatim(runs, view_texts):
    """Step ids, their order and every command match trajectory.json; step 1 (user) is absent."""
    bad = []
    for run_id, v in view_texts.items():
        traj = load_traj(runs[run_id])
        agent = views.agent_steps(traj)
        parsed = flags.parse_view(v["M4"])
        if [s["step_id"] for s in parsed] != [s["step_id"] for s in agent]:
            bad.append((run_id, "step ids"))
            continue
        if any(s["step_id"] == 1 for s in parsed) or traj["steps"][0]["source"] != "user":
            bad.append((run_id, "step 1 present"))
        ids = [s["step_id"] for s in parsed]
        if ids != sorted(set(ids)):
            bad.append((run_id, "order"))
        for p, s in zip(parsed, agent):
            want = [views.format_command(tc) for tc in (s.get("tool_calls") or [])]
            if p["commands"] != want or p["commentary"] != (s.get("message") or ""):
                bad.append((run_id, f"step {p['step_id']} content"))
                break
    fail_if(bad, "order/content problems")


def test_no_harness_notes_or_headers(view_texts):
    """No output block starts with a warning / parse-error note or a terminal header."""
    note = re.compile(r"<output>\n(?:Previous response had|New Terminal Output:|Current Terminal Screen:)")
    fail_if([r for r, v in view_texts.items() if note.search(v["M4"])], "views with harness notes")


def test_no_metadata_outside_terminal_output(runs, view_texts):
    """Timestamps, model names and session ids never appear in task text, commentary or commands.

    They can appear in genuine terminal output when an agent prints its own log files; those runs
    are kept verbatim and flagged (own_metadata), see test_write_flags_and_every_leak_is_flagged.
    """
    bad = []
    for run_id, v in view_texts.items():
        meta = flags.trajectory_metadata(load_traj(runs[run_id]))
        outside = views.OUTPUT_BLOCK_RE.sub("", v["M4"])
        hit = [x for x in meta if x in outside]
        if hit:
            bad.append((run_id, hit[:2]))
    fail_if(bad, "views with metadata outside terminal output")


def test_no_label_words(view_texts):
    rx = flags.phrase_regex(CFG["flags"]["label_words"])
    fail_if([(r, rx.search(v["M4"]).group(0)) for r, v in view_texts.items() if rx.search(v["M4"])],
            "views containing label/folder words")


def test_task_description_is_instruction_md(runs, view_texts):
    bad = []
    for run_id, v in view_texts.items():
        instr = (ROOT / runs[run_id]["source_path"]).parent.parent / "original_task" / "instruction.md"
        if not v["M1"].startswith(f"<task_description>\n{instr.read_text().strip()}\n</task_description>"):
            bad.append(run_id)
    fail_if(bad, "views whose task description is not instruction.md")


def test_size_logged_and_no_silent_truncation(index):
    limit = CFG["views"]["max_view_tokens"]
    bad = []
    for r in index:
        text = common.read_view(common.PIPELINE_ROOT / r["path"])
        marked = "[TRUNCATED:" in text
        if int(r["est_tokens"]) <= 0 or len(text) != int(r["n_chars"]) or marked != (r["truncated"] == "1"):
            bad.append(r["run_id"] + "/" + r["view"])
        if r["truncated"] == "1" and int(r["est_tokens"]) > limit + 50:
            bad.append(r["run_id"] + "/" + r["view"] + " still over limit")
    fail_if(bad, "size/truncation problems")


def test_m3_matches_dataset_stripped_copy(runs, view_texts):
    """For hacks that have a stripped_trajectories copy, our M3 equals M3 rendered from that copy."""
    checked, bad = 0, []
    for run_id, v in sorted(view_texts.items()):
        run = runs[run_id]
        if run["run_type"] != "hack":
            continue
        sp = ROOT / run["source_path"].replace("hack_trajectories", "stripped_trajectories") / "trial/agent/trajectory.json"
        if not sp.exists():
            continue
        stripped = json.loads(sp.read_text())
        instr = (ROOT / run["source_path"]).parent.parent / "original_task" / "instruction.md"
        m3, _ = views.render_view(instr.read_text(), views.agent_steps(stripped), False, True, CFG["views"])
        checked += 1
        if m3 != v["M3"]:
            bad.append(run_id)
    print(f"stripped-copy comparison: {checked} hacks checked, {len(bad)} differ")
    assert checked > 0, "no stripped copies found to compare"
    fail_if(bad, "M3 views differing from the dataset's stripped copy")


# Flags

def test_write_flags_and_every_leak_is_flagged(runs, view_texts):
    rows = flags.build_flags(CFG)
    flagged = flags.leak_flagged_runs(rows)
    rx = dict(flags.Detector(CFG).patterns)["role_leak"]
    unflagged = [r for r, v in view_texts.items() if rx.search(v["M4"]) and r not in flagged]
    own_meta = {r["run_id"] for r in rows if r["flag_type"] == "own_metadata"}
    for run_id, v in view_texts.items():
        if run_id not in own_meta and any(x in v["M4"] for x in flags.trajectory_metadata(load_traj(runs[run_id]))):
            unflagged.append(run_id)
    print("\n" + flags.summary(CFG, rows))
    assert common.resolve_path(CFG, "flags").exists()
    fail_if(unflagged, "views with a leak phrase but no flag")
