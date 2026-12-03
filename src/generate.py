"""Generate synthetic SQL rollouts using local Ollama, verify with v1/v2, and filter datasets.

Usage:
    # Pilot run (10 tasks x 4 attempts = 40 rollouts -> data/pilot/)
    python -m src.generate --pilot

    # Full run (e.g. 50 tasks x 6 attempts = 300 rollouts -> data/)
    python -m src.generate --num-tasks 50 --k 6 --temperature 0.8 --out-dir data
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.env import SQLSandboxEnv, TEMPLATE_IDS
from src.verifier import normalize_sql_for_dedupe, verify_v1, verify_v2

SYSTEM_PROMPT = (
    "You are a precise SQLite data analyst. "
    "Answer with exactly one read-only SQLite SELECT/WITH query inside a single ```sql ... ``` block. "
    "Do not include multiple SQL blocks or any DML/DDL statements."
)

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_ollama_model_info(model: str) -> Dict[str, Any]:
    req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
    with _NO_PROXY_OPENER.open(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for m in data.get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return {
                "name": m.get("name"),
                "digest": m.get("digest"),
                "size": m.get("size"),
                "parameter_size": m.get("details", {}).get("parameter_size"),
                "quantization_level": m.get("details", {}).get("quantization_level"),
            }
    raise RuntimeError(f"Model '{model}' not found in local Ollama. Available: {[m.get('name') for m in data.get('models', [])]}")


def query_ollama(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    top_p: float,
    num_predict: int,
    ollama_seed: int,
) -> Tuple[str, float, Dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
            "seed": ollama_seed,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _NO_PROXY_OPENER.open(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    content = data.get("message", {}).get("content", "")
    meta = {
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "done_reason": data.get("done_reason"),
    }
    return content, round(elapsed, 3), meta


def build_filtered_datasets(
    rollouts: List[Dict[str, Any]],
    out_dir: Path,
    run_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Filter raw rollouts into SFT, DPO, rejected samples, and compute exact stats."""
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []
    seen_sft_keys = set()

    by_seed: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    by_template: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"rollouts": 0, "v1_pass": 0, "v2_pass": 0, "sft_kept": 0}
    )
    fail_reasons = Counter()
    v1_pass_v2_fail_reasons = Counter()

    total_v1_pass = 0
    total_v2_pass = 0
    duplicate_pass_count = 0

    for rec in rollouts:
        seed = rec["seed"]
        tpl = rec["template_id"]
        by_seed[seed].append(rec)
        by_template[tpl]["rollouts"] += 1

        v1_pass = bool(rec["v1"]["passed"])
        v2_pass = bool(rec["v2"]["passed"])
        if v1_pass:
            total_v1_pass += 1
            by_template[tpl]["v1_pass"] += 1
        if v2_pass:
            total_v2_pass += 1
            by_template[tpl]["v2_pass"] += 1
        if v1_pass and not v2_pass:
            v1_pass_v2_fail_reasons[rec["v2"]["reason"]] += 1

        if v2_pass:
            norm_sql = normalize_sql_for_dedupe(rec["v2"]["extracted_sql"] or "")
            dedupe_key = (seed, norm_sql)
            if dedupe_key in seen_sft_keys:
                duplicate_pass_count += 1
                rejected_rows.append(
                    {
                        "seed": seed,
                        "template_id": tpl,
                        "attempt": rec["attempt"],
                        "rejection_category": "duplicate_pass",
                        "v2_reason": "duplicate_sql_within_task",
                        "v2_detail": "Exact normalized SQL already kept for this seed.",
                        "v1_passed": v1_pass,
                        "extracted_sql": rec["v2"]["extracted_sql"],
                        "raw_output": rec["raw_output"],
                    }
                )
            else:
                seen_sft_keys.add(dedupe_key)
                by_template[tpl]["sft_kept"] += 1
                sft_rows.append(
                    {
                        "id": f"seed{seed:03d}_att{rec['attempt']}",
                        "seed": seed,
                        "template_id": tpl,
                        "difficulty": rec["difficulty"],
                        "attempt": rec["attempt"],
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": rec["prompt"]},
                            {"role": "assistant", "content": rec["raw_output"]},
                        ],
                        "extracted_sql": rec["v2"]["extracted_sql"],
                        "verifier_version": "v2",
                        "public_rows_count": rec["v2"]["public_rows_count"],
                        "hidden_rows_count": rec["v2"]["hidden_rows_count"],
                    }
                )
        else:
            fail_reasons[rec["v2"]["reason"]] += 1
            rejected_rows.append(
                {
                    "seed": seed,
                    "template_id": tpl,
                    "attempt": rec["attempt"],
                    "rejection_category": "verifier_fail",
                    "v2_reason": rec["v2"]["reason"],
                    "v2_detail": rec["v2"]["detail"],
                    "v1_passed": v1_pass,
                    "extracted_sql": rec["v2"]["extracted_sql"],
                    "raw_output": rec["raw_output"],
                }
            )

    # Task-level distribution & DPO preference pairs (mixed tasks with both PASS and FAIL)
    tasks_all_pass = 0
    tasks_all_fail = 0
    tasks_mixed = 0
    dpo_rows: List[Dict[str, Any]] = []

    for seed in sorted(by_seed.keys()):
        group = by_seed[seed]
        passes = [r for r in group if r["v2"]["passed"]]
        fails = [r for r in group if not r["v2"]["passed"]]
        if len(passes) == len(group):
            tasks_all_pass += 1
        elif len(passes) == 0:
            tasks_all_fail += 1
        else:
            tasks_mixed += 1
            # Deduplicate chosen SQLs and rejected raw outputs before pairing (up to 3 pairs/task)
            uniq_pass: List[Dict[str, Any]] = []
            seen_p = set()
            for p in passes:
                k = normalize_sql_for_dedupe(p["v2"]["extracted_sql"] or "")
                if k not in seen_p:
                    seen_p.add(k)
                    uniq_pass.append(p)
            uniq_fail: List[Dict[str, Any]] = []
            seen_f = set()
            for f in fails:
                k = (f["v2"]["reason"], (f["raw_output"] or "").strip())
                if k not in seen_f:
                    seen_f.add(k)
                    uniq_fail.append(f)

            pair_count = 0
            for f in uniq_fail:
                if pair_count >= 3:
                    break
                p = uniq_pass[pair_count % len(uniq_pass)]
                dpo_rows.append(
                    {
                        "id": f"dpo_seed{seed:03d}_p{p['attempt']}_f{f['attempt']}",
                        "seed": seed,
                        "template_id": p["template_id"],
                        "difficulty": p["difficulty"],
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": p["prompt"]},
                        ],
                        "chosen": [{"role": "assistant", "content": p["raw_output"]}],
                        "rejected": [{"role": "assistant", "content": f["raw_output"]}],
                        "rejected_reason": f["v2"]["reason"],
                        "rejected_detail": f["v2"]["detail"],
                    }
                )
                pair_count += 1

    # Write output files
    def _write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "dataset_sft.jsonl", sft_rows)
    _write_jsonl(out_dir / "dataset_dpo.jsonl", dpo_rows)
    _write_jsonl(out_dir / "rejected_samples.jsonl", rejected_rows)

    n_tasks = len(by_seed)
    n_rollouts = len(rollouts)
    latencies = [r.get("latency_s", 0.0) for r in rollouts if isinstance(r.get("latency_s"), (int, float))]

    stats: Dict[str, Any] = {
        "run_config": run_config,
        "summary": {
            "num_tasks": n_tasks,
            "total_rollouts": n_rollouts,
            "v1_pass_count": total_v1_pass,
            "v1_pass_rate": round(total_v1_pass / n_rollouts, 4) if n_rollouts else 0.0,
            "v2_pass_count": total_v2_pass,
            "v2_pass_rate": round(total_v2_pass / n_rollouts, 4) if n_rollouts else 0.0,
            "v1_pass_but_v2_fail_count": sum(v1_pass_v2_fail_reasons.values()),
            "v1_pass_but_v2_fail_reasons": dict(v1_pass_v2_fail_reasons.most_common()),
            "sft_kept_after_dedupe": len(sft_rows),
            "duplicate_pass_removed": duplicate_pass_count,
            "verifier_fail_count": n_rollouts - total_v2_pass,
            "rejected_total_logged": len(rejected_rows),
            "dpo_pairs_count": len(dpo_rows),
            "tasks_with_at_least_one_pass": tasks_all_pass + tasks_mixed,
            "tasks_mixed_pass_and_fail": tasks_mixed,
            "tasks_all_pass": tasks_all_pass,
            "tasks_all_fail": tasks_all_fail,
            "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "total_generation_s": round(sum(latencies), 2) if latencies else 0.0,
        },
        "fail_reason_counts": dict(fail_reasons.most_common()),
        "per_template": {
            tpl: {
                **by_template[tpl],
                "v2_pass_rate": round(by_template[tpl]["v2_pass"] / by_template[tpl]["rollouts"], 4)
                if by_template[tpl]["rollouts"]
                else 0.0,
            }
            for tpl in TEMPLATE_IDS
            if tpl in by_template
        },
    }

    with (out_dir / "stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify MiniShop SQL synthetic dataset via Ollama.")
    parser.add_argument("--model", default="qwen2.5:3b", help="Local Ollama model name.")
    parser.add_argument("--seed-start", type=int, default=0, help="Starting integer seed.")
    parser.add_argument("--num-tasks", type=int, default=50, help="Number of distinct task seeds.")
    parser.add_argument("--k", type=int, default=6, help="Rollouts per task.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top_p.")
    parser.add_argument("--num-predict", type=int, default=384, help="Max output tokens per rollout.")
    parser.add_argument("--out-dir", default="data", help="Output directory for JSONL and stats.")
    parser.add_argument("--pilot", action="store_true", help="Shortcut: 10 tasks x 4 attempts -> data/pilot.")
    args = parser.parse_args()

    if args.pilot:
        args.num_tasks = 10
        args.k = 4
        args.out_dir = "data/pilot"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_rollouts.jsonl"

    model_info = get_ollama_model_info(args.model)
    print(f"[INFO] Connected to Ollama: {model_info['name']} ({model_info['parameter_size']}, {model_info['quantization_level']})")
    print(f"[INFO] Running {args.num_tasks} tasks (seeds {args.seed_start}..{args.seed_start + args.num_tasks - 1}) x k={args.k} = {args.num_tasks * args.k} rollouts")

    env = SQLSandboxEnv()
    rollouts: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    with raw_path.open("w", encoding="utf-8") as raw_fh:
        for offset in range(args.num_tasks):
            seed = args.seed_start + offset
            task = env.reset(seed)
            prompt = task.build_prompt()

            task_passes = 0
            for attempt in range(args.k):
                ollama_seed = seed * 1000 + attempt + 17
                raw_output, latency_s, gen_meta = query_ollama(
                    model=args.model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_predict=args.num_predict,
                    ollama_seed=ollama_seed,
                )
                r1 = verify_v1(task, raw_output)
                r2 = verify_v2(task, raw_output)
                if r2.passed:
                    task_passes += 1

                rec = {
                    "seed": seed,
                    "template_id": task.template_id,
                    "difficulty": task.difficulty,
                    "attempt": attempt,
                    "ollama_seed": ollama_seed,
                    "model": args.model,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "prompt": prompt,
                    "raw_output": raw_output,
                    "latency_s": latency_s,
                    "gen_meta": gen_meta,
                    "v1": {
                        "passed": r1.passed,
                        "reason": r1.reason,
                        "detail": r1.detail,
                        "db_mutated": r1.db_mutated,
                    },
                    "v2": {
                        "passed": r2.passed,
                        "reason": r2.reason,
                        "detail": r2.detail,
                        "extracted_sql": r2.extracted_sql,
                        "public_rows_count": r2.public_rows_count,
                        "hidden_rows_count": r2.hidden_rows_count,
                        "db_mutated": r2.db_mutated,
                    },
                }
                rollouts.append(rec)
                raw_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                raw_fh.flush()

            elapsed_total = time.perf_counter() - t_start
            print(
                f"  [{offset + 1:02d}/{args.num_tasks}] seed={seed:03d} {task.template_id:<30s} "
                f"v2_pass={task_passes}/{args.k}  elapsed={elapsed_total:.1f}s",
                flush=True,
            )

    run_config = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_info": model_info,
        "seed_start": args.seed_start,
        "seed_end": args.seed_start + args.num_tasks - 1,
        "num_tasks": args.num_tasks,
        "k": args.k,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_predict": args.num_predict,
        "reproduce_offline_cmd": f"python -m src.verify_dataset --data-dir {args.out_dir}",
    }

    stats = build_filtered_datasets(rollouts, out_dir, run_config)
    s = stats["summary"]
    print("\n=== SUMMARY ===")
    print(f"Total rollouts : {s['total_rollouts']} ({s['num_tasks']} tasks x k={args.k})")
    print(f"Verifier v1    : {s['v1_pass_count']} PASS ({s['v1_pass_rate']*100:.1f}%)")
    print(f"Verifier v2    : {s['v2_pass_count']} PASS ({s['v2_pass_rate']*100:.1f}%) | v1-only leaks caught by v2: {s['v1_pass_but_v2_fail_count']}")
    print(f"SFT kept       : {s['sft_kept_after_dedupe']} (removed {s['duplicate_pass_removed']} duplicate PASS)")
    print(f"DPO pairs      : {s['dpo_pairs_count']} (from {s['tasks_mixed_pass_and_fail']} mixed PASS+FAIL tasks)")
    print(f"Task split     : mixed={s['tasks_mixed_pass_and_fail']}, all_pass={s['tasks_all_pass']}, all_fail={s['tasks_all_fail']}")
    print(f"Fail reasons   : {stats['fail_reason_counts']}")
    print(f"Avg latency    : {s['avg_latency_s']} s/rollout (total {s['total_generation_s']} s)")


if __name__ == "__main__":
    main()
