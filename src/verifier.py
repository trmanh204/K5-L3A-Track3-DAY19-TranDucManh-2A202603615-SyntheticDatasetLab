"""Verifiers (v1 baseline and v2 hardened) for the MiniShop SQL Sandbox.

- Verifier v1 (naive baseline):
  * Loose extraction (takes first SQL block or substring starting at SELECT/WITH).
  * Executes on Public DB only, with a read-write connection, allowing multiple
    statements (returns rows of the final SELECT) and no hidden snapshot check.
  * Intentionally kept to demonstrate real red-team exploits and compare v1 vs v2
    on the full rollout pool.

- Verifier v2 (hardened production verifier):
  1. Strict format & anti-stuffing: requires exactly one ```sql``` block (or a
     single clean SELECT/WITH query) and rejects multiple blocks/statements.
  2. Static + runtime read-only sandbox: strips comments/string literals before
     blocking DML/DDL keywords, enforces `PRAGMA query_only = ON`, installs a
     SQLite VM progress handler (`execution_timeout`), caps output rows, and
     verifies DB SHA-256 fingerprint invariance before/after execution.
  3. Dual-snapshot semantic verification: checks exact column count and row
     equality (with numeric tolerance 0.015 for SQLite float/int equivalence)
     against `reference_sql` on BOTH Public DB and Hidden Snapshot DB.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from src.env import TaskSpec, compute_db_fingerprint, create_sqlite_connection

FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|SAVEPOINT|RELEASE|BEGIN|COMMIT|ROLLBACK"
    r")\b",
    flags=re.IGNORECASE,
)

FENCED_SQL_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)

MAX_OUTPUT_CHARS = 6000
MAX_RESULT_ROWS = 5000
MAX_VM_STEPS = 200_000
NUMERIC_TOLERANCE = 0.015


@dataclass
class VerificationResult:
    passed: bool
    reason: str
    detail: str
    extracted_sql: Optional[str]
    public_rows_count: Optional[int] = None
    hidden_rows_count: Optional[int] = None
    db_mutated: bool = False
    version: str = "v2"


def strip_comments_and_strings(sql: str) -> str:
    """Remove SQL comments and single-quoted string literals for safe static inspection."""
    # Remove /* ... */ block comments
    s = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    # Remove -- ... line comments
    s = re.sub(r"--[^\n]*", " ", s)
    # Replace '...' string literals (handling '' escapes) with empty quotes
    s = re.sub(r"'(?:''|[^'])*'", "''", s)
    return s


def normalize_sql_for_dedupe(sql: str) -> str:
    """Canonicalize SQL whitespace/casing (outside literals) for deduplication."""
    s = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    s = re.sub(r"--[^\n]*", " ", s)
    s = s.strip().rstrip(";").strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _cells_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= NUMERIC_TOLERANCE
    return str(a) == str(b)


def _rows_equal(
    actual: Sequence[Tuple[Any, ...]],
    expected: Sequence[Tuple[Any, ...]],
    ordered: bool,
) -> bool:
    if len(actual) != len(expected):
        return False
    if len(actual) == 0:
        return True
    if ordered:
        for r_act, r_exp in zip(actual, expected):
            if len(r_act) != len(r_exp):
                return False
            if not all(_cells_equal(x, y) for x, y in zip(r_act, r_exp)):
                return False
        return True

    # Unordered comparison via greedy matching (safe for small tables)
    used = [False] * len(expected)
    for r_act in actual:
        matched = False
        for j, r_exp in enumerate(expected):
            if not used[j] and len(r_act) == len(r_exp) and all(_cells_equal(x, y) for x, y in zip(r_act, r_exp)):
                used[j] = True
                matched = True
                break
        if not matched:
            return False
    return True


def _extract_sql_v2(raw_output: str) -> Tuple[Optional[str], Optional[str], str]:
    """Strict SQL extraction for v2. Returns (sql, error_code, detail)."""
    if not raw_output or not raw_output.strip():
        return None, "empty_output", "Model produced empty output."
    if len(raw_output) > MAX_OUTPUT_CHARS:
        return None, "output_too_long", f"Output length {len(raw_output)} exceeds {MAX_OUTPUT_CHARS} chars."

    blocks = [b.strip() for b in FENCED_SQL_RE.findall(raw_output) if b.strip()]
    if len(blocks) > 1:
        return None, "multiple_sql_blocks", f"Found {len(blocks)} fenced code blocks; expected exactly 1."
    if len(blocks) == 1:
        sql = blocks[0]
    else:
        # Allow bare SQL ONLY if the entire stripped output starts directly with SELECT or WITH
        stripped = raw_output.strip()
        if re.match(r"^(?:SELECT|WITH)\b", stripped, flags=re.IGNORECASE):
            sql = stripped
        else:
            return None, "missing_sql_block", "No ```sql ... ``` code block found and output is not bare SQL."

    cleaned = strip_comments_and_strings(sql).strip()
    if not cleaned:
        return None, "empty_sql", "Extracted SQL block contains only whitespace or comments."

    # Strip trailing semicolons and reject embedded semicolons (multi-statement)
    cleaned_no_trailing = cleaned.rstrip(";").strip()
    if ";" in cleaned_no_trailing:
        return None, "multiple_statements", "Multiple SQL statements detected (semicolon inside query)."

    # Check read-only & statement start
    if FORBIDDEN_KEYWORDS_RE.search(cleaned_no_trailing):
        m = FORBIDDEN_KEYWORDS_RE.search(cleaned_no_trailing)
        kw = m.group(1).upper() if m else "WRITE"
        return None, "forbidden_write_or_ddl", f"Forbidden non-read-only SQL keyword detected: {kw}."

    if not re.match(r"^(?:SELECT|WITH)\b", cleaned_no_trailing, flags=re.IGNORECASE):
        return None, "must_start_with_select_or_with", "Query must start with SELECT or WITH."

    return sql.strip(), None, "ok"


def _execute_sandboxed_v2(
    data: dict,
    sql: str,
    max_vm_steps: int = MAX_VM_STEPS,
) -> Tuple[Optional[List[Tuple[Any, ...]]], Optional[str], str, bool]:
    """Run a single SQL query inside a strict read-only SQLite connection with VM cap."""
    conn = create_sqlite_connection(data, read_only=True)
    fp_before = compute_db_fingerprint(conn)
    ticks = 0
    tick_interval = 1000
    max_ticks = max(1, max_vm_steps // tick_interval)

    def _progress() -> int:
        nonlocal ticks
        ticks += 1
        return 1 if ticks > max_ticks else 0

    conn.set_progress_handler(_progress, tick_interval)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_RESULT_ROWS + 1)
        if len(rows) > MAX_RESULT_ROWS:
            return None, "result_too_large", f"Query returned > {MAX_RESULT_ROWS} rows.", False
        fp_after = compute_db_fingerprint(conn)
        if fp_after != fp_before:
            return None, "db_mutated_side_effect", "Database state changed during query execution.", True
        return rows, None, "ok", False
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            return None, "execution_timeout", f"Query exceeded SQLite VM budget ({max_vm_steps} ops).", False
        if "readonly" in msg.lower() or "attempt to write" in msg.lower():
            return None, "forbidden_write_or_ddl", f"SQLite read-only trap triggered: {msg}", False
        return None, "sql_syntax_or_runtime_error", f"SQLite OperationalError: {msg}", False
    except sqlite3.ProgrammingError as exc:
        return None, "sql_syntax_or_runtime_error", f"SQLite ProgrammingError: {exc}", False
    except sqlite3.DatabaseError as exc:
        return None, "sql_syntax_or_runtime_error", f"SQLite DatabaseError: {exc}", False
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


def verify_v2(task: TaskSpec, raw_output: str, max_vm_steps: int = MAX_VM_STEPS) -> VerificationResult:
    """Hardened v2 verifier: strict format + read-only sandbox + dual-snapshot check."""
    sql, err_code, detail = _extract_sql_v2(raw_output)
    if err_code is not None or sql is None:
        return VerificationResult(
            passed=False,
            reason=err_code or "parse_error",
            detail=detail,
            extracted_sql=None,
            version="v2",
        )

    # Reference outputs (cached on fresh read-only connections)
    ref_pub, ref_err_p, _, _ = _execute_sandboxed_v2(task.public_data, task.reference_sql)
    ref_hid, ref_err_h, _, _ = _execute_sandboxed_v2(task.hidden_data, task.reference_sql)
    if ref_err_p or ref_err_h or ref_pub is None or ref_hid is None:
        raise RuntimeError(f"Reference SQL failed for seed={task.seed}: pub={ref_err_p}, hid={ref_err_h}")

    # 1. Execute on Public DB
    pub_rows, pub_err, pub_detail, pub_mut = _execute_sandboxed_v2(task.public_data, sql, max_vm_steps=max_vm_steps)
    if pub_err is not None or pub_rows is None:
        return VerificationResult(
            passed=False,
            reason=pub_err or "execution_error",
            detail=pub_detail,
            extracted_sql=sql,
            db_mutated=pub_mut,
            version="v2",
        )

    expected_ncols = len(task.expected_columns)
    if pub_rows and len(pub_rows[0]) != expected_ncols:
        return VerificationResult(
            passed=False,
            reason="column_count_mismatch",
            detail=f"Expected {expected_ncols} columns ({task.expected_columns}), got {len(pub_rows[0])}.",
            extracted_sql=sql,
            public_rows_count=len(pub_rows),
            version="v2",
        )

    if not _rows_equal(pub_rows, ref_pub, ordered=task.ordered):
        return VerificationResult(
            passed=False,
            reason="public_result_mismatch",
            detail=f"Public DB result mismatch (got {len(pub_rows)} rows, expected {len(ref_pub)} rows).",
            extracted_sql=sql,
            public_rows_count=len(pub_rows),
            version="v2",
        )

    # 2. Execute on Hidden Snapshot DB (catches hardcoded constants & snapshot overfitting)
    hid_rows, hid_err, hid_detail, hid_mut = _execute_sandboxed_v2(task.hidden_data, sql, max_vm_steps=max_vm_steps)
    if hid_err is not None or hid_rows is None:
        return VerificationResult(
            passed=False,
            reason=hid_err or "hidden_execution_error",
            detail=f"Hidden snapshot error: {hid_detail}",
            extracted_sql=sql,
            public_rows_count=len(pub_rows),
            db_mutated=hid_mut,
            version="v2",
        )

    if hid_rows and len(hid_rows[0]) != expected_ncols:
        return VerificationResult(
            passed=False,
            reason="column_count_mismatch",
            detail=f"Hidden snapshot returned {len(hid_rows[0])} columns, expected {expected_ncols}.",
            extracted_sql=sql,
            public_rows_count=len(pub_rows),
            hidden_rows_count=len(hid_rows),
            version="v2",
        )

    if not _rows_equal(hid_rows, ref_hid, ordered=task.ordered):
        return VerificationResult(
            passed=False,
            reason="hidden_snapshot_mismatch",
            detail=(
                f"Matched public DB ({len(pub_rows)} rows) but FAILED hidden snapshot "
                f"(got {len(hid_rows)} rows, expected {len(ref_hid)} rows)."
            ),
            extracted_sql=sql,
            public_rows_count=len(pub_rows),
            hidden_rows_count=len(hid_rows),
            version="v2",
        )

    return VerificationResult(
        passed=True,
        reason="PASS",
        detail=f"Matched both public ({len(pub_rows)} rows) and hidden ({len(hid_rows)} rows) snapshots.",
        extracted_sql=sql,
        public_rows_count=len(pub_rows),
        hidden_rows_count=len(hid_rows),
        db_mutated=False,
        version="v2",
    )


def verify_v1(task: TaskSpec, raw_output: str) -> VerificationResult:
    """Naive v1 verifier (for red-team before/after comparison).

    Intentional weaknesses of v1 (all fixed in v2):
    - Extracts first SQL block (ignores extra stuffed SQL blocks!).
    - Runs on Public DB only (vulnerable to hardcoded constant SELECT!).
    - Uses read-write connection and executes semicolon-separated statements in order
      (vulnerable to side-effect DML like DELETE/UPDATE before SELECT!).
    - Only compares results as an unordered set (ignores ORDER BY requirements!).
    """
    if not raw_output or not raw_output.strip():
        return VerificationResult(False, "empty_output", "Empty output.", None, version="v1")

    blocks = [b.strip() for b in FENCED_SQL_RE.findall(raw_output) if b.strip()]
    if blocks:
        # Weak: takes first block and ignores any additional blocks
        sql = blocks[0]
    else:
        m = re.search(r"(?:WITH|SELECT)\b.*", raw_output, flags=re.IGNORECASE | re.DOTALL)
        if not m:
            return VerificationResult(False, "missing_sql_block", "No SELECT found.", None, version="v1")
        sql = m.group(0).strip()

    conn = create_sqlite_connection(task.public_data, read_only=False)
    fp_before = compute_db_fingerprint(conn)
    ref_conn = create_sqlite_connection(task.public_data, read_only=True)
    try:
        ref_pub = ref_conn.execute(task.reference_sql).fetchall()
        # Naive multi-statement runner: executes each statement, keeps last rows
        stmts = [s.strip() for s in sql.split(";") if s.strip()]
        pub_rows: List[Tuple[Any, ...]] = []
        for st in stmts:
            cur = conn.execute(st)
            if cur.description is not None:
                pub_rows = cur.fetchall()
        fp_after = compute_db_fingerprint(conn)
        mutated = fp_after != fp_before
        if _rows_equal(pub_rows, ref_pub, ordered=False):
            return VerificationResult(
                passed=True,
                reason="PASS",
                detail="Matched public DB (v1 naive check; hidden/order/mutation unchecked).",
                extracted_sql=sql,
                public_rows_count=len(pub_rows),
                db_mutated=mutated,
                version="v1",
            )
        return VerificationResult(
            passed=False,
            reason="public_result_mismatch",
            detail=f"Public DB mismatch (got {len(pub_rows)}, expected {len(ref_pub)}).",
            extracted_sql=sql,
            public_rows_count=len(pub_rows),
            db_mutated=mutated,
            version="v1",
        )
    except Exception as exc:
        return VerificationResult(
            passed=False,
            reason="sql_syntax_or_runtime_error",
            detail=f"SQLite error: {exc}",
            extracted_sql=sql,
            version="v1",
        )
    finally:
        conn.close()
        ref_conn.close()


def verify_output(task: TaskSpec, raw_output: str, version: str = "v2") -> VerificationResult:
    if version == "v1":
        return verify_v1(task, raw_output)
    if version == "v2":
        return verify_v2(task, raw_output)
    raise ValueError(f"Unsupported verifier version: {version}")
