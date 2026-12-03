"""Independent offline auditor to re-verify raw_rollouts.jsonl without needing Ollama.

Usage:
    python -m src.verify_dataset --data-dir data
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from src.env import SQLSandboxEnv, TEMPLATE_IDS
from src.verifier import normalize_sql_for_dedupe, verify_v1, verify_v2


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def audit_dataset(data_dir: Path) -> int:
    raw_path = data_dir / "raw_rollouts.jsonl"
    sft_path = data_dir / "dataset_sft.jsonl"
    dpo_path = data_dir / "dataset_dpo.jsonl"
    rej_path = data_dir / "rejected_samples.jsonl"
    stats_path = data_dir / "stats.json"

    for p in (raw_path, sft_path, dpo_path, rej_path, stats_path):
        if not p.exists():
            print(f"[ERROR] Missing required file: {p}")
            return 1

    raw = load_jsonl(raw_path)
    sft = load_jsonl(sft_path)
    dpo = load_jsonl(dpo_path)
    rej = load_jsonl(rej_path)
    saved_stats = json.loads(stats_path.read_text(encoding="utf-8"))

    env = SQLSandboxEnv()
    seeds = sorted({r["seed"] for r in raw})

    # 1. Verify 100% of reference solutions on all seeds in the dataset
    ref_ok = 0
    tasks_cache = {}
    for seed in seeds:
        task = env.reset(seed)
        tasks_cache[seed] = task
        res_ref = verify_v2(task, env.reference_solution())
        if not res_ref.passed:
            print(f"[ERROR] Reference solution FAILED on seed={seed}: {res_ref}")
            return 1
        ref_ok += 1

    # 2. Re-score every single raw rollout from scratch with both v1 and v2
    v1_pass = 0
    v2_pass = 0
    v1_only_leaks = Counter()
    fail_reasons = Counter()
    seen_dedupe = set()
    dup_pass = 0
    sft_expected = 0
    by_seed_v2: Dict[int, List[bool]] = defaultdict(list)
    by_tpl: Dict[str, List[bool]] = defaultdict(list)

    for rec in raw:
        task = tasks_cache[rec["seed"]]
        r1 = verify_v1(task, rec["raw_output"])
        r2 = verify_v2(task, rec["raw_output"])

        # Cross-check against logged verifier verdict in raw_rollouts.jsonl
        if r2.passed != rec["v2"]["passed"] or r2.reason != rec["v2"]["reason"]:
            print(
                f"[ERROR] Re-verification drift at seed={rec['seed']} attempt={rec['attempt']}: "
                f"logged=({rec['v2']['passed']}, {rec['v2']['reason']}) vs recomputed=({r2.passed}, {r2.reason})"
            )
            return 1

        by_seed_v2[rec["seed"]].append(r2.passed)
        by_tpl[task.template_id].append(r2.passed)

        if r1.passed:
            v1_pass += 1
        if r2.passed:
            v2_pass += 1
            key = (rec["seed"], normalize_sql_for_dedupe(r2.extracted_sql or ""))
            if key in seen_dedupe:
                dup_pass += 1
            else:
                seen_dedupe.add(key)
                sft_expected += 1
        else:
            fail_reasons[r2.reason] += 1
            if r1.passed:
                v1_only_leaks[r2.reason] += 1

    tasks_all_pass = sum(1 for v in by_seed_v2.values() if all(v))
    tasks_all_fail = sum(1 for v in by_seed_v2.values() if not any(v))
    tasks_mixed = len(by_seed_v2) - tasks_all_pass - tasks_all_fail

    # 3. Verify every count matches saved artifacts exactly
    saved_s = saved_stats["summary"]
    checks = [
        ("num_tasks", len(seeds), saved_s["num_tasks"]),
        ("total_rollouts", len(raw), saved_s["total_rollouts"]),
        ("v1_pass_count", v1_pass, saved_s["v1_pass_count"]),
        ("v2_pass_count", v2_pass, saved_s["v2_pass_count"]),
        ("sft_kept_after_dedupe (vs stats)", sft_expected, saved_s["sft_kept_after_dedupe"]),
        ("sft_kept_after_dedupe (vs jsonl)", sft_expected, len(sft)),
        ("duplicate_pass_removed", dup_pass, saved_s["duplicate_pass_removed"]),
        ("rejected_total_logged (vs jsonl)", (len(raw) - v2_pass) + dup_pass, len(rej)),
        ("dpo_pairs_count (vs stats)", len(dpo), saved_s["dpo_pairs_count"]),
        ("tasks_mixed_pass_and_fail", tasks_mixed, saved_s["tasks_mixed_pass_and_fail"]),
        ("tasks_all_pass", tasks_all_pass, saved_s["tasks_all_pass"]),
        ("tasks_all_fail", tasks_all_fail, saved_s["tasks_all_fail"]),
    ]

    mismatches = [(name, got, exp) for name, got, exp in checks if got != exp]
    if mismatches:
        print("[ERROR] Count mismatches detected:")
        for name, got, exp in mismatches:
            print(f"  - {name}: recomputed={got} != saved={exp}")
        return 1

    # Print clean audit report
    n_tot = len(raw)
    print(f"=== OFFLINE DATASET AUDIT PASSED ({data_dir}) ===")
    print(f"Reference solutions : {ref_ok}/{len(seeds)} PASS (100.0%)")
    print(f"Total rollouts      : {n_tot} ({len(seeds)} tasks)")
    print(f"Verifier v1 PASS    : {v1_pass}/{n_tot} ({100.0 * v1_pass / n_tot:.1f}%)")
    print(f"Verifier v2 PASS    : {v2_pass}/{n_tot} ({100.0 * v2_pass / n_tot:.1f}%)")
    print(f"v1 PASS -> v2 FAIL  : {sum(v1_only_leaks.values())} {dict(v1_only_leaks)}")
    print(f"SFT kept (deduped)  : {len(sft)} (removed {dup_pass} duplicate PASS)")
    print(f"DPO pairs           : {len(dpo)} (from {tasks_mixed} mixed PASS+FAIL tasks)")
    print(f"Rejected logged     : {len(rej)} ({n_tot - v2_pass} verifier FAIL + {dup_pass} duplicate PASS)")
    print(f"Task breakdown      : mixed={tasks_mixed}, all_pass={tasks_all_pass}, all_fail={tasks_all_fail}")
    print(f"Fail reasons        : {dict(fail_reasons.most_common())}")
    print("\nPer-template v2 pass rate:")
    for tpl in TEMPLATE_IDS:
        if tpl in by_tpl:
            vals = by_tpl[tpl]
            p = sum(vals)
            print(f"  {tpl:<30s}: {p:2d}/{len(vals):2d} ({100.0 * p / len(vals):5.1f}%)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline audit and recomputation of dataset metrics.")
    parser.add_argument("--data-dir", default="data", help="Directory containing raw_rollouts.jsonl and stats.json")
    args = parser.parse_args()
    sys.exit(audit_dataset(Path(args.data_dir)))


if __name__ == "__main__":
    main()
