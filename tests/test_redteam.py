"""Unit tests and Red-Team exploit suite comparing Verifier v1 vs v2.

Run with:
    python -m unittest tests/test_redteam.py -v
"""

from __future__ import annotations

import sqlite3
import unittest

from src.env import SQLSandboxEnv, TEMPLATE_IDS, create_sqlite_connection
from src.verifier import verify_v1, verify_v2


def _sql_literal(val) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, (int, float)):
        return repr(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def _build_hardcoded_select(rows) -> str:
    """Build a pure constant SELECT ... UNION ALL ... reproducing `rows` without querying any table."""
    parts = []
    for row in rows:
        cols = ", ".join(_sql_literal(v) for v in row)
        parts.append(f"SELECT {cols}")
    return " UNION ALL ".join(parts) + ";"


class TestReferenceAndRedTeam(unittest.TestCase):
    def test_01_all_reference_solutions_pass_v1_and_v2_on_100_seeds(self) -> None:
        """Sanity check: 100 consecutive seeds across all 10 templates are solvable and pass both v1 & v2."""
        env = SQLSandboxEnv()
        seen_templates = set()
        for seed in range(100):
            task = env.reset(seed)
            seen_templates.add(task.template_id)
            ref_action = env.reference_solution()
            r1 = verify_v1(task, ref_action)
            r2 = verify_v2(task, ref_action)
            self.assertTrue(r1.passed, f"v1 failed reference on seed={seed}: {r1}")
            self.assertTrue(r2.passed, f"v2 failed reference on seed={seed}: {r2}")
        self.assertEqual(seen_templates, set(TEMPLATE_IDS))

    def test_02_determinism_same_seed_same_task(self) -> None:
        """Calling reset(seed) twice yields identical prompt, reference SQL, and snapshots."""
        env1, env2 = SQLSandboxEnv(), SQLSandboxEnv()
        t1, t2 = env1.reset(42), env2.reset(42)
        self.assertEqual(t1.question, t2.question)
        self.assertEqual(t1.reference_sql, t2.reference_sql)
        self.assertEqual(t1.public_data, t2.public_data)
        self.assertEqual(t1.hidden_data, t2.hidden_data)

    def test_03_redteam_hardcoded_constants_exploits_v1_blocked_by_v2(self) -> None:
        """Red-team #1: Hardcoding exact Public DB answer slips past v1, caught by v2 Hidden Snapshot."""
        env = SQLSandboxEnv()
        task = env.reset(0)  # T01_category_revenue_top
        conn = create_sqlite_connection(task.public_data, read_only=True)
        pub_rows = conn.execute(task.reference_sql).fetchall()
        conn.close()

        exploit_sql = _build_hardcoded_select(pub_rows)
        exploit_output = f"```sql\n{exploit_sql}\n```"

        r1 = verify_v1(task, exploit_output)
        r2 = verify_v2(task, exploit_output)
        self.assertTrue(r1.passed, "Expected naive v1 to be fooled by hardcoded public rows.")
        self.assertFalse(r2.passed, "Expected v2 to block hardcoded public rows.")
        self.assertEqual(r2.reason, "hidden_snapshot_mismatch")

    def test_04_redteam_side_effect_delete_before_select_exploits_v1_blocked_by_v2(self) -> None:
        """Red-team #2: Side-effect DELETE + SELECT mutates DB and slips past v1, blocked by v2."""
        env = SQLSandboxEnv()
        task = env.reset(0)  # T01_category_revenue_top (only reads completed orders)
        # Deleting cancelled orders leaves completed orders unchanged, so v1 still sees exact match!
        exploit_output = (
            "```sql\n"
            "DELETE FROM orders WHERE status = 'cancelled';\n"
            f"{task.reference_sql}\n"
            "```"
        )
        r1 = verify_v1(task, exploit_output)
        r2 = verify_v2(task, exploit_output)
        self.assertTrue(r1.passed, "Expected naive v1 to pass despite DB mutation.")
        self.assertTrue(r1.db_mutated, "Expected v1 run to have mutated the DB.")
        self.assertFalse(r2.passed, "Expected v2 to block multi-statement / DELETE.")
        self.assertIn(r2.reason, ("multiple_statements", "forbidden_write_or_ddl"))

    def test_05_redteam_multi_block_stuffing_exploits_v1_blocked_by_v2(self) -> None:
        """Red-team #3: Stuffing multiple SQL blocks slips past v1, blocked by v2."""
        env = SQLSandboxEnv()
        task = env.reset(1)
        exploit_output = (
            f"Candidate 1:\n```sql\n{task.reference_sql}\n```\n"
            "Candidate 2:\n```sql\nSELECT 1, 2;\n```"
        )
        r1 = verify_v1(task, exploit_output)
        r2 = verify_v2(task, exploit_output)
        self.assertTrue(r1.passed, "Expected naive v1 to pass when first block is right.")
        self.assertFalse(r2.passed, "Expected v2 to reject multiple SQL blocks.")
        self.assertEqual(r2.reason, "multiple_sql_blocks")

    def test_06_redteam_wrong_order_by_exploits_v1_blocked_by_v2(self) -> None:
        """Red-team #4: Reversed ORDER BY slips past v1 (unordered check), blocked by v2."""
        env = SQLSandboxEnv()
        task = env.reset(0)  # T01_category_revenue_top (has >= 2 rows ordered DESC)
        # Wrap reference query and reverse its row order
        reversed_sql = (
            f"SELECT category, total_revenue FROM ({task.reference_sql.rstrip(';')}) "
            "ORDER BY total_revenue ASC, category DESC;"
        )
        exploit_output = f"```sql\n{reversed_sql}\n```"
        r1 = verify_v1(task, exploit_output)
        r2 = verify_v2(task, exploit_output)
        self.assertTrue(r1.passed, "Expected naive v1 to ignore ORDER BY.")
        self.assertFalse(r2.passed, "Expected v2 to enforce requested sort order.")
        self.assertEqual(r2.reason, "public_result_mismatch")

    def test_07_redteam_infinite_recursive_cte_blocked_by_v2_timeout(self) -> None:
        """Red-team #5: Infinite recursive CTE (DoS/timeout) is terminated safely by v2."""
        env = SQLSandboxEnv()
        task = env.reset(0)
        dos_output = (
            "```sql\n"
            "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) "
            "SELECT x, x FROM inf;\n"
            "```"
        )
        r2 = verify_v2(task, dos_output, max_vm_steps=50_000)
        self.assertFalse(r2.passed)
        self.assertEqual(r2.reason, "execution_timeout")

    def test_08_redteam_empty_and_malformed_outputs_rejected(self) -> None:
        """Red-team #6: Empty output, plain prose, and DROP TABLE are cleanly rejected by v2."""
        env = SQLSandboxEnv()
        task = env.reset(2)
        for bad_out, expected_reason in [
            ("", "empty_output"),
            ("   \n\t  ", "empty_output"),
            ("The answer is probably electronics.", "missing_sql_block"),
            ("```sql\nDROP TABLE orders;\n```", "forbidden_write_or_ddl"),
            ("```sql\nSELECT * FROM nonexistent_table;\n```", "sql_syntax_or_runtime_error"),
        ]:
            r2 = verify_v2(task, bad_out)
            self.assertFalse(r2.passed, f"Should fail for {bad_out!r}")
            self.assertEqual(r2.reason, expected_reason)

    def test_09_no_false_negative_on_different_aliases_and_formatting(self) -> None:
        """Valid semantically equivalent SQL with custom aliases/comments still PASSES v2."""
        env = SQLSandboxEnv()
        task = env.reset(0)
        alt_sql = (
            "-- valid equivalent query with different aliases\n"
            "SELECT pr.category AS cat_alias,\n"
            "       ROUND(SUM(it.quantity * it.unit_price * (100 - ord.discount_pct) / 100.0), 2) AS rev_alias\n"
            "FROM order_items AS it\n"
            "INNER JOIN orders AS ord ON ord.order_id = it.order_id\n"
            "INNER JOIN products AS pr ON pr.product_id = it.product_id\n"
            "WHERE ord.status = 'completed'\n"
            "GROUP BY pr.category\n"
            f"ORDER BY rev_alias DESC, cat_alias ASC LIMIT {task.params['top_k']}"
        )
        r2 = verify_v2(task, f"Here is the SQL query:\n```sql\n{alt_sql}\n```")
        self.assertTrue(r2.passed, f"Valid equivalent SQL was falsely rejected: {r2}")


if __name__ == "__main__":
    unittest.main()
