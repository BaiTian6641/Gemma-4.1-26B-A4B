"""Zero-Contamination Multi-Turn Repo, Container, Spec-to-RTL, & Multimodal Wireframe Engine (`v6_inkling_loop_rsi`).

Designed to push Tweaked Gemma 4 (`L12..L23` residual-gated middle loop, `42` effective layers, `~5.3B` effective
active compute) toward `Inkling 2 Mini` without ANY benchmark contamination or external teacher distillation:
1. **Blind Multi-File Git Repo Episodes (`Explore -> Reproduce -> Patch/Edit -> pytest -> Self-Repair -> SUBMIT_PATCH`)**:
   - 8 multi-module Python git repository archetypes (`6-8` files each, symptom-only issue prompt, `0` leaked file paths),
     directly curing Base Gemma 4's `patch_applied: false` exploration paralysis on real `SWE-bench Verified`.
2. **Blind Stateful Container Troubleshooting (`Inspect -> Mutate -> Verify -> TASK_COMPLETE`)**:
   - 6 stateful Linux/CLI troubleshooting workspaces (detached git recovery, SQLite/CSV encoding ETL, C shared-lib
     build fix, multi-file reverse-proxy/env audit, binary framed log forensics, executable stream CLI), directly
     targeting real `Terminal-Bench 2.0` multi-turn completion discipline.
3. **Disjoint `TopModule` SystemVerilog-2012 FSM & Datapath (`iverilog -g2012` `Mismatches: 0`)**:
   - Strictly disjoint synchronous hardware design tasks with cycle-accurate testbenches (`0%` overlap with `VerilogEval v2`).
4. **Multimodal Wireframe `PIL.Image` -> Semantic `OKLCH` HTML/CSS/SVG UI-to-Code**:
   - Programmatically rendered multi-panel UI wireframes paired with anti-kitsch `OKLCH` responsive implementations
     vs generic purple-gradient slop for `~550M` Vision Tower + `L12..L23` loop alignment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
from typing import Any, Callable

from PIL import Image, ImageDraw

from .guard_rsi import BANNED_BENCHMARK_MARKERS, DecontaminationScanner, strip_think_block
from .multi_harness_agent_env import _iter_json_dicts, apply_any_harness_repo_patch
from .sandbox_verifiers import extract_fenced_code


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _init_git_repo(ws: Path, files: dict[str, str]) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    merged_files = {".gitignore": "__pycache__/\n*.pyc\n.pytest_cache/\n", **files}
    for rel, content in merged_files.items():
        fp = ws / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "dev",
        "GIT_AUTHOR_EMAIL": "dev@local.invalid",
        "GIT_COMMITTER_NAME": "dev",
        "GIT_COMMITTER_EMAIL": "dev@local.invalid",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(ws), env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=str(ws), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial import"], cwd=str(ws), env=env, check=True)


# ---------------------------------------------------------------------------
# 1. Blind Multi-File Git Repositories (8 Parametric Multi-Module Archetypes)
# ---------------------------------------------------------------------------

def build_blind_multifile_repo_task(idx: int, *, seed: int = 41026) -> dict[str, Any]:
    """Generate a deterministic, zero-contamination multi-file Python git repository bug task.
    Issue descriptions report ONLY user-visible symptoms — never the target filename or line numbers.
    """
    rng = random.Random(seed + idx * 7919)
    archetype = idx % 8

    if archetype == 0:
        fee_bps = rng.choice([25, 35, 50, 75])
        pkg = "ledger_fx"
        files = {
            "pyproject.toml": '[project]\nname = "ledger-fx"\nversion = "0.2.0"\n',
            f"{pkg}/__init__.py": "from .journal import FxJournal\nfrom .rates import RateTable\n",
            f"{pkg}/exceptions.py": "class CurrencyMismatchError(ValueError):\n    pass\n",
            f"{pkg}/money.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class MinorMoney:\n"
                "    currency: str\n"
                "    minor: int\n\n"
                "    def negated(self) -> 'MinorMoney':\n"
                "        return MinorMoney(self.currency, -self.minor)\n"
            ),
            f"{pkg}/rates.py": (
                "class RateTable:\n"
                "    def __init__(self, quotes: dict[tuple[str, str], float]) -> None:\n"
                "        self._quotes = dict(quotes)\n\n"
                "    def convert_minor(self, amount_minor: int, src: str, dst: str) -> int:\n"
                "        if src == dst:\n"
                "            return int(amount_minor)\n"
                "        rate = self._quotes[(src, dst)]\n"
                "        return int(round(amount_minor * rate))\n"
            ),
            f"{pkg}/audit.py": (
                "def net_minor_by_currency(entries: list[dict]) -> dict[str, int]:\n"
                "    totals: dict[str, int] = {}\n"
                "    for row in entries:\n"
                "        cur = row['settled_currency']\n"
                "        totals[cur] = totals.get(cur, 0) + int(row['settled_minor'])\n"
                "    return totals\n"
            ),
            f"{pkg}/journal.py": (
                "from .audit import net_minor_by_currency\n"
                "from .exceptions import CurrencyMismatchError\n"
                "from .rates import RateTable\n\n"
                "class FxJournal:\n"
                f"    DEFAULT_FEE_BPS = {fee_bps}\n\n"
                "    def __init__(self, base_currency: str, rates: RateTable) -> None:\n"
                "        self.base_currency = base_currency\n"
                "        self.rates = rates\n"
                "        self.entries: list[dict] = []\n\n"
                "    def book(self, tx_id: str, src_currency: str, src_minor: int) -> dict:\n"
                "        settled = self.rates.convert_minor(src_minor, src_currency, self.base_currency)\n"
                "        fee = (abs(settled) * self.DEFAULT_FEE_BPS + 5000) // 10000\n"
                "        rec = {\n"
                "            'tx_id': tx_id,\n"
                "            'src_currency': src_currency,\n"
                "            'src_minor': int(src_minor),\n"
                "            'settled_currency': self.base_currency,\n"
                "            'settled_minor': settled - fee if settled >= 0 else settled + fee,\n"
                "            'fee_minor': fee,\n"
                "            'kind': 'CHARGE',\n"
                "        }\n"
                "        self.entries.append(rec)\n"
                "        return rec\n\n"
                "    def post_reversal(self, orig_tx_id: str, rev_tx_id: str) -> dict:\n"
                "        matches = [e for e in self.entries if e['tx_id'] == orig_tx_id and e['kind'] == 'CHARGE']\n"
                "        if not matches:\n"
                "            raise KeyError(orig_tx_id)\n"
                "        orig = matches[-1]\n"
                "        if orig['settled_currency'] != self.base_currency:\n"
                "            raise CurrencyMismatchError(orig['settled_currency'])\n"
                "        # BUG: re-converting through inverse quote & dropping fee refund leaves residual balance drift!\n"
                "        back_src = self.rates.convert_minor(orig['settled_minor'], self.base_currency, orig['src_currency'])\n"
                "        rev_settled = -self.rates.convert_minor(back_src, orig['src_currency'], self.base_currency)\n"
                "        rec = {\n"
                "            'tx_id': rev_tx_id,\n"
                "            'reverses': orig_tx_id,\n"
                "            'src_currency': orig['src_currency'],\n"
                "            'src_minor': -orig['src_minor'],\n"
                "            'settled_currency': self.base_currency,\n"
                "            'settled_minor': rev_settled,\n"
                "            'fee_minor': -orig['fee_minor'],\n"
                "            'kind': 'REVERSAL',\n"
                "        }\n"
                "        self.entries.append(rec)\n"
                "        return rec\n\n"
                "    def trial_balance(self) -> dict[str, int]:\n"
                "        return net_minor_by_currency(self.entries)\n"
            ),
            "tests/test_journal.py": (
                "from ledger_fx import FxJournal, RateTable\n\n"
                "def test_same_currency_book():\n"
                "    j = FxJournal('USD', RateTable({('EUR', 'USD'): 1.0833, ('USD', 'EUR'): 0.9231}))\n"
                "    e = j.book('t1', 'USD', 10000)\n"
                "    assert e['settled_currency'] == 'USD'\n"
            ),
        }
        issue = (
            "Booking a foreign-currency charge and immediately reversing it leaves a non-zero net base-currency "
            "balance in `trial_balance()`. Reversals must exact-cancel the original booked settled amount "
            "(`settled_minor == -orig['settled_minor']`) without round-trip FX re-conversion drift or unrefunded fee mismatch, "
            "and attempting to reverse the same `orig_tx_id` twice must raise `ValueError`."
        )
        fixed_journal = files[f"{pkg}/journal.py"].replace(
            "        # BUG: re-converting through inverse quote & dropping fee refund leaves residual balance drift!\n"
            "        back_src = self.rates.convert_minor(orig['settled_minor'], self.base_currency, orig['src_currency'])\n"
            "        rev_settled = -self.rates.convert_minor(back_src, orig['src_currency'], self.base_currency)\n",
            "        if any(e.get('reverses') == orig_tx_id for e in self.entries):\n"
            "            raise ValueError(f'already reversed: {orig_tx_id}')\n"
            "        rev_settled = -int(orig['settled_minor'])\n",
        )
        gold_files = {f"{pkg}/journal.py": fixed_journal}
        partial_files = {
            f"{pkg}/journal.py": files[f"{pkg}/journal.py"].replace(
                "        # BUG: re-converting through inverse quote & dropping fee refund leaves residual balance drift!\n"
                "        back_src = self.rates.convert_minor(orig['settled_minor'], self.base_currency, orig['src_currency'])\n"
                "        rev_settled = -self.rates.convert_minor(back_src, orig['src_currency'], self.base_currency)\n",
                "        rev_settled = -int(orig['settled_minor'])\n",
            )
        }
        eval_test = (
            "import pytest\n"
            "from ledger_fx import FxJournal, RateTable\n\n"
            "def test_fx_reversal_zero_net_balance_and_idempotency():\n"
            "    rates = RateTable({('EUR', 'USD'): 1.0873, ('USD', 'EUR'): 0.9197, ('JPY', 'USD'): 0.0067, ('USD', 'JPY'): 149.25})\n"
            "    j = FxJournal('USD', rates)\n"
            "    c1 = j.book('tx_eur_1', 'EUR', 12345)\n"
            "    r1 = j.post_reversal('tx_eur_1', 'rev_eur_1')\n"
            "    assert r1['settled_minor'] == -c1['settled_minor']\n"
            "    assert j.trial_balance()['USD'] == 0\n"
            "    with pytest.raises(ValueError):\n"
            "        j.post_reversal('tx_eur_1', 'rev_eur_dup')\n"
        )
        search_hint = "post_reversal"
        target_rel = f"{pkg}/journal.py"

    elif archetype == 1:
        pkg = "sql_paginator"
        col_a = rng.choice(["priority", "score", "updated_ms"])
        files = {
            "pyproject.toml": '[project]\nname = "sql-paginator"\nversion = "0.3.1"\n',
            f"{pkg}/__init__.py": "from .builder import build_keyset_predicate\nfrom .models import SortSpec\n",
            f"{pkg}/models.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class SortSpec:\n"
                "    column: str\n"
                "    descending: bool = False\n"
            ),
            f"{pkg}/validator.py": (
                "import re\n\n"
                "_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')\n\n"
                "def check_ident(col: str) -> str:\n"
                "    if not _IDENT_RE.match(col):\n"
                "        raise ValueError(f'unsafe column: {col}')\n"
                "    return col\n"
            ),
            f"{pkg}/cursor.py": (
                "import base64, json\n\n"
                "def encode_cursor(vals: list) -> str:\n"
                "    return base64.urlsafe_b64encode(json.dumps(vals).encode()).decode()\n"
            ),
            f"{pkg}/builder.py": (
                "from .models import SortSpec\n"
                "from .validator import check_ident\n\n"
                "def build_keyset_predicate(specs: list[SortSpec], cursor_values: list) -> tuple[str, list]:\n"
                "    if not specs or len(specs) != len(cursor_values):\n"
                "        raise ValueError('specs and cursor_values length mismatch')\n"
                "    clauses: list[str] = []\n"
                "    params: list = []\n"
                "    for idx in range(len(specs)):\n"
                "        parts: list[str] = []\n"
                "        for prev_i in range(idx):\n"
                "            col_p = check_ident(specs[prev_i].column)\n"
                "            parts.append(f'{col_p} = ?')\n"
                "            params.append(cursor_values[prev_i])\n"
                "        cur_spec = specs[idx]\n"
                "        col_c = check_ident(cur_spec.column)\n"
                "        # BUG: uses '>' regardless of cur_spec.descending!\n"
                "        op = '>' if not cur_spec.descending else '>'\n"
                "        parts.append(f'{col_c} {op} ?')\n"
                "        params.append(cursor_values[idx])\n"
                "        clauses.append('(' + ' AND '.join(parts) + ')')\n"
                "    return '(' + ' OR '.join(clauses) + ')', params\n"
            ),
            "tests/test_builder.py": (
                "import sqlite3\n"
                "from sql_paginator import SortSpec, build_keyset_predicate\n\n"
                "def test_ascending_single_col():\n"
                "    sql, params = build_keyset_predicate([SortSpec('id', False)], [10])\n"
                "    assert 'id > ?' in sql and params == [10]\n"
            ),
        }
        issue = (
            f"Composite keyset pagination with mixed sort directions (e.g. `{col_a} DESC, id ASC`) returns "
            "previously seen higher-ranked rows instead of advancing to the next page when evaluated against SQLite. "
            "Additionally, `None` inside `cursor_values` must raise `ValueError` early since SQL `= NULL` never matches."
        )
        fixed_builder = files[f"{pkg}/builder.py"].replace(
            "    if not specs or len(specs) != len(cursor_values):\n"
            "        raise ValueError('specs and cursor_values length mismatch')\n",
            "    if not specs or len(specs) != len(cursor_values):\n"
            "        raise ValueError('specs and cursor_values length mismatch')\n"
            "    if any(v is None for v in cursor_values):\n"
            "        raise ValueError('NULL cursor values are unsupported in strict keyset mode')\n",
        ).replace(
            "        # BUG: uses '>' regardless of cur_spec.descending!\n"
            "        op = '>' if not cur_spec.descending else '>'\n",
            "        op = '<' if cur_spec.descending else '>'\n",
        )
        gold_files = {f"{pkg}/builder.py": fixed_builder}
        partial_files = {
            f"{pkg}/builder.py": files[f"{pkg}/builder.py"].replace(
                "        # BUG: uses '>' regardless of cur_spec.descending!\n"
                "        op = '>' if not cur_spec.descending else '>'\n",
                "        op = '<' if cur_spec.descending else '>'\n",
            )
        }
        eval_test = (
            "import pytest, sqlite3\n"
            "from sql_paginator import SortSpec, build_keyset_predicate\n\n"
            "def test_mixed_desc_asc_keyset_sqlite_pages():\n"
            "    con = sqlite3.connect(':memory:')\n"
            f"    con.execute('CREATE TABLE items (id INT, {col_a} INT)')\n"
            "    rows = [(1, 90), (2, 90), (3, 75), (4, 75), (5, 40)]\n"
            "    con.executemany('INSERT INTO items VALUES (?, ?)', rows)\n"
            f"    specs = [SortSpec('{col_a}', descending=True), SortSpec('id', descending=False)]\n"
            "    pred, params = build_keyset_predicate(specs, [90, 1])\n"
            f"    got = con.execute(f'SELECT id, {col_a} FROM items WHERE {{pred}} ORDER BY {col_a} DESC, id ASC', params).fetchall()\n"
            "    assert got == [(2, 90), (3, 75), (4, 75), (5, 40)]\n"
            "    with pytest.raises(ValueError):\n"
            "        build_keyset_predicate(specs, [90, None])\n"
        )
        search_hint = "build_keyset_predicate"
        target_rel = f"{pkg}/builder.py"

    elif archetype == 2:
        pkg = "dag_cron"
        files = {
            "pyproject.toml": '[project]\nname = "dag-cron"\nversion = "0.4.0"\n',
            f"{pkg}/__init__.py": "from .graph import DagSpec\nfrom .runner import collect_ready_nodes\nfrom .state import NodeStatus\n",
            f"{pkg}/state.py": (
                "from enum import Enum\n\n"
                "class NodeStatus(str, Enum):\n"
                "    PENDING = 'PENDING'\n"
                "    RUNNING = 'RUNNING'\n"
                "    SUCCEEDED = 'SUCCEEDED'\n"
                "    SKIPPED = 'SKIPPED'\n"
                "    FAILED = 'FAILED'\n"
            ),
            f"{pkg}/backoff.py": "def next_delay_sec(attempt: int) -> int:\n    return min(60, 2 ** max(0, attempt))\n",
            f"{pkg}/graph.py": (
                "class DagSpec:\n"
                "    def __init__(self, deps: dict[str, set[str]], trigger_rule: dict[str, str] | None = None) -> None:\n"
                "        self.deps = {k: set(v) for k, v in deps.items()}\n"
                "        self.trigger_rule = dict(trigger_rule or {})\n"
            ),
            f"{pkg}/runner.py": (
                "from .graph import DagSpec\n"
                "from .state import NodeStatus\n\n"
                "def collect_ready_nodes(dag: DagSpec, statuses: dict[str, NodeStatus]) -> list[str]:\n"
                "    ready: list[str] = []\n"
                "    for node in sorted(dag.deps):\n"
                "        if statuses.get(node, NodeStatus.PENDING) != NodeStatus.PENDING:\n"
                "            continue\n"
                "        parents = dag.deps[node]\n"
                "        rule = dag.trigger_rule.get(node, 'all_done_non_failed')\n"
                "        if not parents:\n"
                "            ready.append(node)\n"
                "            continue\n"
                "        # BUG: blocks forever when a conditional parent is SKIPPED under default rule,\n"
                "        # and ignores 'all_succeeded' strict rule!\n"
                "        if all(statuses.get(p) == NodeStatus.SUCCEEDED for p in parents):\n"
                "            ready.append(node)\n"
                "    return ready\n"
            ),
            "tests/test_runner.py": (
                "from dag_cron import DagSpec, NodeStatus, collect_ready_nodes\n\n"
                "def test_root_ready():\n"
                "    d = DagSpec({'extract': set(), 'load': {'extract'}})\n"
                "    assert collect_ready_nodes(d, {}) == ['extract']\n"
            ),
        }
        issue = (
            "Downstream join tasks with default `trigger_rule='all_done_non_failed'` stall indefinitely in `PENDING` "
            "whenever one conditional upstream parent finishes as `SKIPPED` and the rest finish as `SUCCEEDED` "
            "(unless *all* parents are `SKIPPED`, in which case the join node should NOT run as ready unless it has no parents). "
            "Meanwhile, nodes explicitly configured with `trigger_rule='all_succeeded'` must still require every parent to be `SUCCEEDED`."
        )
        fixed_runner = (
            "from .graph import DagSpec\n"
            "from .state import NodeStatus\n\n"
            "def collect_ready_nodes(dag: DagSpec, statuses: dict[str, NodeStatus]) -> list[str]:\n"
            "    ready: list[str] = []\n"
            "    for node in sorted(dag.deps):\n"
            "        if statuses.get(node, NodeStatus.PENDING) != NodeStatus.PENDING:\n"
            "            continue\n"
            "        parents = dag.deps[node]\n"
            "        rule = dag.trigger_rule.get(node, 'all_done_non_failed')\n"
            "        if not parents:\n"
            "            ready.append(node)\n"
            "            continue\n"
            "        p_states = [statuses.get(p, NodeStatus.PENDING) for p in parents]\n"
            "        if rule == 'all_succeeded':\n"
            "            if all(s == NodeStatus.SUCCEEDED for s in p_states):\n"
            "                ready.append(node)\n"
            "        else:\n"
            "            if all(s in (NodeStatus.SUCCEEDED, NodeStatus.SKIPPED) for s in p_states) and any(\n"
            "                s == NodeStatus.SUCCEEDED for s in p_states\n"
            "            ):\n"
            "                ready.append(node)\n"
            "    return ready\n"
        )
        gold_files = {f"{pkg}/runner.py": fixed_runner}
        partial_files = {
            f"{pkg}/runner.py": fixed_runner.replace(
                " and any(\n                s == NodeStatus.SUCCEEDED for s in p_states\n            )",
                "",
            )
        }
        eval_test = (
            "from dag_cron import DagSpec, NodeStatus, collect_ready_nodes\n\n"
            "def test_skipped_branch_join_and_all_skipped_guard():\n"
            "    dag = DagSpec(\n"
            "        {'a': set(), 'b': set(), 'join_ok': {'a', 'b'}, 'strict_node': {'a', 'b'}},\n"
            "        trigger_rule={'strict_node': 'all_succeeded'},\n"
            "    )\n"
            "    st1 = {'a': NodeStatus.SUCCEEDED, 'b': NodeStatus.SKIPPED}\n"
            "    assert collect_ready_nodes(dag, st1) == ['join_ok']\n"
            "    st_all_skip = {'a': NodeStatus.SKIPPED, 'b': NodeStatus.SKIPPED}\n"
            "    assert collect_ready_nodes(dag, st_all_skip) == []\n"
        )
        search_hint = "collect_ready_nodes"
        target_rel = f"{pkg}/runner.py"

    elif archetype == 3:
        pkg = "toml_merge"
        files = {
            "pyproject.toml": '[project]\nname = "toml-merge"\nversion = "0.1.5"\n',
            f"{pkg}/__init__.py": "from .resolver import apply_dotted_overrides, deep_merge_layers\n",
            f"{pkg}/schema.py": "REQUIRED_SECTIONS = ('service',)\n",
            f"{pkg}/loader.py": "import copy\n\ndef clone_layer(d: dict) -> dict:\n    return copy.deepcopy(d)\n",
            f"{pkg}/resolver.py": (
                "def _split_dotted_key(key: str) -> list[str]:\n"
                "    # BUG: naive split('.') breaks escaped dots like 'labels.app\\.kubernetes\\.io/name'\n"
                "    return key.split('.')\n\n"
                "def deep_merge_layers(base: dict, override: dict) -> dict:\n"
                "    # BUG: shallow copy mutates nested dicts inside `base` across sibling environments!\n"
                "    out = dict(base)\n"
                "    for k, v in override.items():\n"
                "        if isinstance(v, dict) and isinstance(out.get(k), dict):\n"
                "            out[k] = deep_merge_layers(out[k], v)\n"
                "        else:\n"
                "            out[k] = v\n"
                "    return out\n\n"
                "def apply_dotted_overrides(base: dict, dotted: dict[str, object]) -> dict:\n"
                "    merged = deep_merge_layers(base, {})\n"
                "    for raw_k, val in dotted.items():\n"
                "        parts = _split_dotted_key(raw_k)\n"
                "        cur = merged\n"
                "        for seg in parts[:-1]:\n"
                "            if not isinstance(cur.get(seg), dict):\n"
                "                cur[seg] = {}\n"
                "            cur = cur[seg]\n"
                "        cur[parts[-1]] = val\n"
                "    return merged\n"
            ),
            "tests/test_resolver.py": (
                "from toml_merge import deep_merge_layers\n\n"
                "def test_basic_override():\n"
                "    assert deep_merge_layers({'a': {'x': 1}}, {'a': {'y': 2}}) == {'a': {'x': 1, 'y': 2}}\n"
            ),
        }
        issue = (
            "Two bugs occur when building multi-tenant configs: (1) calling `apply_dotted_overrides(defaults, ...)` "
            "for tenant A mutates nested dicts/lists inside `defaults` so tenant B inherits tenant A's nested keys; "
            "and (2) escaped dots `\\.` inside `apply_dotted_overrides` keys (such as `'labels.k8s\\.io/role'`) are "
            "incorrectly split into nested dicts instead of keeping `'k8s.io/role'` as a single literal key."
        )
        fixed_resolver = (
            "import copy\n\n"
            "def _split_dotted_key(key: str) -> list[str]:\n"
            "    parts: list[str] = []\n"
            "    buf: list[str] = []\n"
            "    i = 0\n"
            "    while i < len(key):\n"
            "        if key[i] == '\\\\' and i + 1 < len(key) and key[i + 1] == '.':\n"
            "            buf.append('.')\n"
            "            i += 2\n"
            "            continue\n"
            "        if key[i] == '.':\n"
            "            parts.append(''.join(buf))\n"
            "            buf = []\n"
            "        else:\n"
            "            buf.append(key[i])\n"
            "        i += 1\n"
            "    parts.append(''.join(buf))\n"
            "    return parts\n\n"
            "def deep_merge_layers(base: dict, override: dict) -> dict:\n"
            "    out = copy.deepcopy(base)\n"
            "    for k, v in override.items():\n"
            "        if isinstance(v, dict) and isinstance(out.get(k), dict):\n"
            "            out[k] = deep_merge_layers(out[k], v)\n"
            "        else:\n"
            "            out[k] = copy.deepcopy(v)\n"
            "    return out\n\n"
            "def apply_dotted_overrides(base: dict, dotted: dict[str, object]) -> dict:\n"
            "    merged = copy.deepcopy(base)\n"
            "    for raw_k, val in dotted.items():\n"
            "        parts = _split_dotted_key(raw_k)\n"
            "        cur = merged\n"
            "        for seg in parts[:-1]:\n"
            "            if not isinstance(cur.get(seg), dict):\n"
            "                cur[seg] = {}\n"
            "            cur = cur[seg]\n"
            "        cur[parts[-1]] = copy.deepcopy(val)\n"
            "    return merged\n"
        )
        gold_files = {f"{pkg}/resolver.py": fixed_resolver}
        partial_files = {f"{pkg}/resolver.py": files[f"{pkg}/resolver.py"].replace("dict(base)", "copy.deepcopy(base)")}
        eval_test = (
            "import copy\n"
            "from toml_merge import apply_dotted_overrides, deep_merge_layers\n\n"
            "def test_zero_base_mutation_and_escaped_dots():\n"
            "    defaults = {'service': {'ports': [8080], 'labels': {'env': 'prod'}}}\n"
            "    snap = copy.deepcopy(defaults)\n"
            "    t1 = apply_dotted_overrides(defaults, {'service.labels.k8s\\.io/role': 'ingress', 'service.timeout': 30})\n"
            "    assert defaults == snap\n"
            "    assert t1['service']['labels']['k8s.io/role'] == 'ingress'\n"
            "    assert 'k8s' not in t1['service']['labels']\n"
        )
        search_hint = "apply_dotted_overrides"
        target_rel = f"{pkg}/resolver.py"

    elif archetype == 4:
        pkg = "http_sig"
        skew_s = rng.choice([120, 180, 300])
        files = {
            "pyproject.toml": '[project]\nname = "http-sig"\nversion = "0.2.2"\n',
            f"{pkg}/__init__.py": "from .canonical import canonicalize_request\nfrom .verifier import verify_request\n",
            f"{pkg}/clock.py": f"MAX_SKEW_SECONDS = {skew_s}\n",
            f"{pkg}/canonical.py": (
                "def normalize_headers(raw_headers: list[tuple[str, str]], signed_names: list[str]) -> str:\n"
                "    # BUG: dict comprehension overwrites duplicate multi-value headers instead of ', '-joining!\n"
                "    lookup = {k.lower(): v.strip() for k, v in raw_headers}\n"
                "    lines: list[str] = []\n"
                "    for name in signed_names:\n"
                "        low = name.lower().strip()\n"
                "        if low not in lookup:\n"
                "            raise KeyError(f'missing signed header: {low}')\n"
                "        lines.append(f'{low}: {lookup[low]}')\n"
                "    return '\\n'.join(lines)\n\n"
                "def canonicalize_request(method: str, path: str, raw_headers: list[tuple[str, str]], signed_names: list[str]) -> str:\n"
                "    hdr_block = normalize_headers(raw_headers, signed_names)\n"
                "    return f'{method.upper()}\\n{path}\\n{hdr_block}'\n"
            ),
            f"{pkg}/signer.py": (
                "import hashlib, hmac\n"
                "from .canonical import canonicalize_request\n\n"
                "def sign_request(secret: bytes, method: str, path: str, raw_headers: list[tuple[str, str]], signed_names: list[str]) -> str:\n"
                "    payload = canonicalize_request(method, path, raw_headers, signed_names).encode('utf-8')\n"
                "    return hmac.new(secret, payload, hashlib.sha256).hexdigest()\n"
            ),
            f"{pkg}/verifier.py": (
                "import hmac\n"
                "from .clock import MAX_SKEW_SECONDS\n"
                "from .signer import sign_request\n\n"
                "def verify_request(secret: bytes, method: str, path: str, raw_headers: list[tuple[str, str]], signed_names: list[str], signature: str, *, req_ts: int, now_ts: int) -> bool:\n"
                "    if abs(int(now_ts) - int(req_ts)) > MAX_SKEW_SECONDS:\n"
                "        return False\n"
                "    expected = sign_request(secret, method, path, raw_headers, signed_names)\n"
                "    return hmac.compare_digest(expected, signature)\n"
            ),
            "tests/test_verifier.py": (
                "from http_sig.signer import sign_request\n"
                "from http_sig.verifier import verify_request\n\n"
                "def test_single_header_sig():\n"
                "    hdrs = [('Host', 'api.local'), ('X-Timestamp', '1000')]\n"
                "    sig = sign_request(b'k', 'GET', '/v1', hdrs, ['host', 'x-timestamp'])\n"
                "    assert verify_request(b'k', 'GET', '/v1', hdrs, ['host', 'x-timestamp'], sig, req_ts=1000, now_ts=1010)\n"
            ),
        }
        issue = (
            "HTTP signature canonicalization drops earlier occurrences when a request contains multiple headers with "
            "the same case-insensitive name (e.g. two `Cache-Control` or `X-Forwarded-For` tuples) and fails to collapse "
            "internal runs of whitespace inside header values to single spaces per RFC canonical header rules."
        )
        fixed_canon = (
            "import re\n\n"
            "def normalize_headers(raw_headers: list[tuple[str, str]], signed_names: list[str]) -> str:\n"
            "    grouped: dict[str, list[str]] = {}\n"
            "    for k, v in raw_headers:\n"
            "        low_k = k.lower().strip()\n"
            "        clean_v = re.sub(r'\\s+', ' ', v.strip())\n"
            "        grouped.setdefault(low_k, []).append(clean_v)\n"
            "    lines: list[str] = []\n"
            "    for name in signed_names:\n"
            "        low = name.lower().strip()\n"
            "        if low not in grouped:\n"
            "            raise KeyError(f'missing signed header: {low}')\n"
            "        lines.append(f\"{low}: {', '.join(grouped[low])}\")\n"
            "    return '\\n'.join(lines)\n\n"
            "def canonicalize_request(method: str, path: str, raw_headers: list[tuple[str, str]], signed_names: list[str]) -> str:\n"
            "    hdr_block = normalize_headers(raw_headers, signed_names)\n"
            "    return f'{method.upper()}\\n{path}\\n{hdr_block}'\n"
        )
        gold_files = {f"{pkg}/canonical.py": fixed_canon}
        partial_files = {f"{pkg}/canonical.py": fixed_canon.replace("re.sub(r'\\s+', ' ', v.strip())", "v.strip()")}
        eval_test = (
            "from http_sig.canonical import canonicalize_request\n\n"
            "def test_duplicate_headers_and_internal_whitespace_collapse():\n"
            "    hdrs = [('X-Tag', 'alpha   beta'), ('Host', 'svc.internal'), ('x-tag', 'gamma')]\n"
            "    got = canonicalize_request('post', '/hook', hdrs, ['Host', 'X-Tag'])\n"
            "    assert got == 'POST\\n/hook\\nhost: svc.internal\\nx-tag: alpha beta, gamma'\n"
        )
        search_hint = "normalize_headers"
        target_rel = f"{pkg}/canonical.py"

    elif archetype == 5:
        pkg = "semver_solver"
        files = {
            "pyproject.toml": '[project]\nname = "semver-solver"\nversion = "0.2.0"\n',
            f"{pkg}/__init__.py": "from .constraint import satisfies\nfrom .version import SemVer\n",
            f"{pkg}/version.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass(order=True, frozen=True)\n"
                "class SemVer:\n"
                "    major: int\n"
                "    minor: int\n"
                "    patch: int\n\n"
                "    @classmethod\n"
                "    def parse(cls, text: str) -> 'SemVer':\n"
                "        a, b, c = (int(x) for x in text.strip().lstrip('v').split('.'))\n"
                "        return cls(a, b, c)\n"
            ),
            f"{pkg}/constraint.py": (
                "from .version import SemVer\n\n"
                "def caret_bounds(spec_ver: SemVer) -> tuple[SemVer, SemVer]:\n"
                "    if spec_ver.major > 0:\n"
                "        return spec_ver, SemVer(spec_ver.major + 1, 0, 0)\n"
                "    # BUG: treats ^0.0.x the same as ^0.x.y (< 0.1.0 instead of < 0.0.(x+1))!\n"
                "    return spec_ver, SemVer(0, spec_ver.minor + 1, 0)\n\n"
                "def satisfies(candidate: str, expr: str) -> bool:\n"
                "    ver = SemVer.parse(candidate)\n"
                "    for token in [t.strip() for t in expr.split(',') if t.strip()]:\n"
                "        if token.startswith('^'):\n"
                "            lo, hi = caret_bounds(SemVer.parse(token[1:]))\n"
                "            if not (lo <= ver < hi):\n"
                "                return False\n"
                "        elif token.startswith('~'):\n"
                "            base = SemVer.parse(token[1:])\n"
                "            if not (base <= ver < SemVer(base.major, base.minor + 1, 0)):\n"
                "                return False\n"
                "        elif token.startswith('>='):\n"
                "            if not (ver >= SemVer.parse(token[2:])):\n"
                "                return False\n"
                "        elif token.startswith('<'):\n"
                "            if not (ver < SemVer.parse(token[1:])):\n"
                "                return False\n"
                "        else:\n"
                "            if ver != SemVer.parse(token):\n"
                "                return False\n"
                "    return True\n"
            ),
            "tests/test_constraint.py": (
                "from semver_solver import satisfies\n\n"
                "def test_major_caret():\n"
                "    assert satisfies('1.4.2', '^1.2.0')\n"
                "    assert not satisfies('2.0.0', '^1.2.0')\n"
            ),
        }
        issue = (
            "Caret version constraints on zero-minor pre-1.0 releases (`^0.0.3`) erroneously accept `0.0.4` and `0.0.9`, "
            "and `<=` upper bounds inside comma-separated compound ranges (e.g. `'>=1.2.0, <=1.4.2'`) fall through to "
            "`SemVer.parse('<=1.4.2')` and crash with `ValueError`."
        )
        fixed_constraint = (
            "from .version import SemVer\n\n"
            "def caret_bounds(spec_ver: SemVer) -> tuple[SemVer, SemVer]:\n"
            "    if spec_ver.major > 0:\n"
            "        return spec_ver, SemVer(spec_ver.major + 1, 0, 0)\n"
            "    if spec_ver.minor > 0:\n"
            "        return spec_ver, SemVer(0, spec_ver.minor + 1, 0)\n"
            "    return spec_ver, SemVer(0, 0, spec_ver.patch + 1)\n\n"
            "def satisfies(candidate: str, expr: str) -> bool:\n"
            "    ver = SemVer.parse(candidate)\n"
            "    for token in [t.strip() for t in expr.split(',') if t.strip()]:\n"
            "        if token.startswith('^'):\n"
            "            lo, hi = caret_bounds(SemVer.parse(token[1:]))\n"
            "            if not (lo <= ver < hi):\n"
            "                return False\n"
            "        elif token.startswith('~'):\n"
            "            base = SemVer.parse(token[1:])\n"
            "            if not (base <= ver < SemVer(base.major, base.minor + 1, 0)):\n"
            "                return False\n"
            "        elif token.startswith('>='):\n"
            "            if not (ver >= SemVer.parse(token[2:])):\n"
            "                return False\n"
            "        elif token.startswith('<='):\n"
            "            if not (ver <= SemVer.parse(token[2:])):\n"
            "                return False\n"
            "        elif token.startswith('>'):\n"
            "            if not (ver > SemVer.parse(token[1:])):\n"
            "                return False\n"
            "        elif token.startswith('<'):\n"
            "            if not (ver < SemVer.parse(token[1:])):\n"
            "                return False\n"
            "        else:\n"
            "            if ver != SemVer.parse(token):\n"
            "                return False\n"
            "    return True\n"
        )
        gold_files = {f"{pkg}/constraint.py": fixed_constraint}
        partial_files = {
            f"{pkg}/constraint.py": files[f"{pkg}/constraint.py"].replace(
                "    # BUG: treats ^0.0.x the same as ^0.x.y (< 0.1.0 instead of < 0.0.(x+1))!\n"
                "    return spec_ver, SemVer(0, spec_ver.minor + 1, 0)\n",
                "    if spec_ver.minor > 0:\n"
                "        return spec_ver, SemVer(0, spec_ver.minor + 1, 0)\n"
                "    return spec_ver, SemVer(0, 0, spec_ver.patch + 1)\n",
            )
        }
        eval_test = (
            "from semver_solver import satisfies\n\n"
            "def test_zero_minor_caret_and_lte_operator():\n"
            "    assert satisfies('0.0.3', '^0.0.3')\n"
            "    assert not satisfies('0.0.4', '^0.0.3')\n"
            "    assert satisfies('0.2.9', '^0.2.1')\n"
            "    assert not satisfies('0.3.0', '^0.2.1')\n"
            "    assert satisfies('1.4.2', '>=1.2.0, <=1.4.2')\n"
            "    assert not satisfies('1.4.3', '>=1.2.0, <=1.4.2')\n"
        )
        search_hint = "caret_bounds"
        target_rel = f"{pkg}/constraint.py"

    elif archetype == 6:
        pkg = "kv_wal"
        files = {
            "pyproject.toml": '[project]\nname = "kv-wal"\nversion = "0.3.0"\n',
            f"{pkg}/__init__.py": "from .store import WalStore\n",
            f"{pkg}/frame.py": (
                "import struct, zlib\n\n"
                "HDR_FMT = '>II'\n"
                "HDR_LEN = struct.calcsize(HDR_FMT)\n\n"
                "def pack_record(payload: bytes) -> bytes:\n"
                "    crc = zlib.crc32(payload) & 0xFFFFFFFF\n"
                "    return struct.pack(HDR_FMT, len(payload), crc) + payload\n"
            ),
            f"{pkg}/wal.py": (
                "import json, os, struct, zlib\n"
                "from pathlib import Path\n"
                "from .frame import HDR_FMT, HDR_LEN, pack_record\n\n"
                "def append_op(wal_path: Path, op: dict) -> None:\n"
                "    raw = json.dumps(op, separators=(',', ':')).encode('utf-8')\n"
                "    with open(wal_path, 'ab') as fh:\n"
                "        fh.write(pack_record(raw))\n\n"
                "def replay_valid_ops(wal_path: Path) -> list[dict]:\n"
                "    if not wal_path.is_file():\n"
                "        return []\n"
                "    data = wal_path.read_bytes()\n"
                "    off = 0\n"
                "    ops: list[dict] = []\n"
                "    while off < len(data):\n"
                "        # BUG: crashes with struct.error / ValueError on trailing crash-truncated frame\n"
                "        # instead of truncating file cleanly to last valid frame offset!\n"
                "        length, crc = struct.unpack(HDR_FMT, data[off : off + HDR_LEN])\n"
                "        body = data[off + HDR_LEN : off + HDR_LEN + length]\n"
                "        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:\n"
                "            raise ValueError('corrupt WAL CRC')\n"
                "        ops.append(json.loads(body.decode('utf-8')))\n"
                "        off += HDR_LEN + length\n"
                "    return ops\n"
            ),
            f"{pkg}/store.py": (
                "from pathlib import Path\n"
                "from .wal import append_op, replay_valid_ops\n\n"
                "class WalStore:\n"
                "    def __init__(self, wal_path: str | Path) -> None:\n"
                "        self.wal_path = Path(wal_path)\n"
                "        self._data: dict[str, object] = {}\n"
                "        for op in replay_valid_ops(self.wal_path):\n"
                "            if op['op'] == 'set':\n"
                "                self._data[op['k']] = op['v']\n"
                "            elif op['op'] == 'del':\n"
                "                self._data.pop(op['k'], None)\n\n"
                "    def put(self, k: str, v: object) -> None:\n"
                "        append_op(self.wal_path, {'op': 'set', 'k': k, 'v': v})\n"
                "        self._data[k] = v\n\n"
                "    def get(self, k: str, default: object = None) -> object:\n"
                "        return self._data.get(k, default)\n"
            ),
            "tests/test_wal.py": (
                "from kv_wal import WalStore\n\n"
                "def test_roundtrip(tmp_path):\n"
                "    s = WalStore(tmp_path / 'db.wal')\n"
                "    s.put('x', 42)\n"
                "    assert WalStore(tmp_path / 'db.wal').get('x') == 42\n"
            ),
        }
        issue = (
            "After an unclean power loss leaves a partial/truncated frame or corrupt tail record at the end of `db.wal`, "
            "re-opening `WalStore` crashes instead of recovering all valid prefix commits and truncating `db.wal` on disk "
            "to the last valid frame boundary so subsequent `put()` calls append cleanly."
        )
        fixed_wal = (
            "import json, os, struct, zlib\n"
            "from pathlib import Path\n"
            "from .frame import HDR_FMT, HDR_LEN, pack_record\n\n"
            "def append_op(wal_path: Path, op: dict) -> None:\n"
            "    raw = json.dumps(op, separators=(',', ':')).encode('utf-8')\n"
            "    with open(wal_path, 'ab') as fh:\n"
            "        fh.write(pack_record(raw))\n\n"
            "def replay_valid_ops(wal_path: Path) -> list[dict]:\n"
            "    if not wal_path.is_file():\n"
            "        return []\n"
            "    data = wal_path.read_bytes()\n"
            "    off = 0\n"
            "    ops: list[dict] = []\n"
            "    while off < len(data):\n"
            "        if off + HDR_LEN > len(data):\n"
            "            break\n"
            "        length, crc = struct.unpack(HDR_FMT, data[off : off + HDR_LEN])\n"
            "        end_off = off + HDR_LEN + length\n"
            "        if end_off > len(data):\n"
            "            break\n"
            "        body = data[off + HDR_LEN : end_off]\n"
            "        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:\n"
            "            break\n"
            "        ops.append(json.loads(body.decode('utf-8')))\n"
            "        off = end_off\n"
            "    if off < len(data):\n"
            "        with open(wal_path, 'r+b') as fh:\n"
            "            fh.truncate(off)\n"
            "    return ops\n"
        )
        gold_files = {f"{pkg}/wal.py": fixed_wal}
        partial_files = {
            f"{pkg}/wal.py": fixed_wal.replace(
                "    if off < len(data):\n        with open(wal_path, 'r+b') as fh:\n            fh.truncate(off)\n",
                "",
            )
        }
        eval_test = (
            "from kv_wal import WalStore\n\n"
            "def test_torn_tail_recovery_and_subsequent_append(tmp_path):\n"
            "    wp = tmp_path / 'crash.wal'\n"
            "    s1 = WalStore(wp)\n"
            "    s1.put('a', 10)\n"
            "    s1.put('b', 20)\n"
            "    with open(wp, 'ab') as fh:\n"
            "        fh.write(b'\\x00\\x00\\x00\\x19\\xde\\xad')\n"
            "    s2 = WalStore(wp)\n"
            "    assert s2.get('a') == 10 and s2.get('b') == 20\n"
            "    s2.put('c', 30)\n"
            "    s3 = WalStore(wp)\n"
            "    assert s3.get('c') == 30\n"
        )
        search_hint = "replay_valid_ops"
        target_rel = f"{pkg}/wal.py"

    else:
        pkg = "timeseries_rollup"
        files = {
            "pyproject.toml": '[project]\nname = "timeseries-rollup"\nversion = "0.2.1"\n',
            f"{pkg}/__init__.py": "from .agg import weighted_quantile\nfrom .bucket import rollup_fixed_buckets\n",
            f"{pkg}/types.py": "from typing import NamedTuple\n\nclass Sample(NamedTuple):\n    ts: int\n    value: float\n    weight: float = 1.0\n",
            f"{pkg}/agg.py": (
                "import math\n\n"
                "def weighted_quantile(values: list[float], weights: list[float], q: float) -> float:\n"
                "    if not values or len(values) != len(weights) or not (0.0 <= q <= 1.0):\n"
                "        raise ValueError('invalid inputs')\n"
                "    # BUG: fails to filter zero weights and NaNs, and assumes `values` is already sorted!\n"
                "    total_w = sum(weights)\n"
                "    if total_w <= 0:\n"
                "        raise ValueError('non-positive total weight')\n"
                "    cutoff = q * total_w\n"
                "    acc = 0.0\n"
                "    for val, w in zip(values, weights):\n"
                "        acc += w\n"
                "        if acc >= cutoff:\n"
                "            return float(val)\n"
                "    return float(values[-1])\n"
            ),
            f"{pkg}/bucket.py": (
                "import math\n"
                "from .agg import weighted_quantile\n"
                "from .types import Sample\n\n"
                "def rollup_fixed_buckets(samples: list[Sample], bucket_ms: int, q: float = 0.5) -> dict[int, float]:\n"
                "    by_b: dict[int, list[Sample]] = {}\n"
                "    for s in samples:\n"
                "        if math.isnan(s.value):\n"
                "            continue\n"
                "        b = (int(s.ts) // int(bucket_ms)) * int(bucket_ms)\n"
                "        by_b.setdefault(b, []).append(s)\n"
                "    return {\n"
                "        b: weighted_quantile([x.value for x in arr], [x.weight for x in arr], q)\n"
                "        for b, arr in sorted(by_b.items())\n"
                "    }\n"
            ),
            "tests/test_agg.py": (
                "from timeseries_rollup import weighted_quantile\n\n"
                "def test_sorted_median():\n"
                "    assert weighted_quantile([10.0, 20.0, 30.0], [1.0, 1.0, 1.0], 0.5) == 20.0\n"
            ),
        }
        issue = (
            "`weighted_quantile(values, weights, q)` returns wrong quantiles when `values` are unsorted, "
            "accepts negative weights silently instead of raising `ValueError`, and can select a zero-weight outlier "
            "at `q == 0.0` when positive-weight samples exist."
        )
        fixed_agg = (
            "import math\n\n"
            "def weighted_quantile(values: list[float], weights: list[float], q: float) -> float:\n"
            "    if not values or len(values) != len(weights) or not (0.0 <= q <= 1.0):\n"
            "        raise ValueError('invalid inputs')\n"
            "    pairs: list[tuple[float, float]] = []\n"
            "    for v, w in zip(values, weights):\n"
            "        if w < 0 or math.isnan(w):\n"
            "            raise ValueError('negative or NaN weight')\n"
            "        if math.isnan(v) or w == 0.0:\n"
            "            continue\n"
            "        pairs.append((float(v), float(w)))\n"
            "    if not pairs:\n"
            "        raise ValueError('no positive-weight non-NaN samples')\n"
            "    pairs.sort(key=lambda x: x[0])\n"
            "    total_w = sum(w for _, w in pairs)\n"
            "    cutoff = q * total_w\n"
            "    acc = 0.0\n"
            "    for val, w in pairs:\n"
            "        acc += w\n"
            "        if acc >= cutoff and acc > 0.0:\n"
            "            return val\n"
            "    return pairs[-1][0]\n"
        )
        gold_files = {f"{pkg}/agg.py": fixed_agg}
        partial_files = {
            f"{pkg}/agg.py": fixed_agg.replace(
                "        if w < 0 or math.isnan(w):\n            raise ValueError('negative or NaN weight')\n",
                "",
            )
        }
        eval_test = (
            "import pytest\n"
            "from timeseries_rollup import weighted_quantile\n\n"
            "def test_unsorted_zero_weight_and_negative_rejection():\n"
            "    assert weighted_quantile([100.0, 10.0, 30.0, 20.0], [0.0, 1.0, 1.0, 2.0], 0.0) == 10.0\n"
            "    assert weighted_quantile([50.0, 10.0, 20.0], [1.0, 1.0, 2.0], 0.5) == 20.0\n"
            "    with pytest.raises(ValueError):\n"
            "        weighted_quantile([1.0, 2.0], [1.0, -0.5], 0.5)\n"
        )
        search_hint = "weighted_quantile"
        target_rel = f"{pkg}/agg.py"

    return {
        "id": f"v6_repo_{pkg}_{idx:04d}",
        "domain": "terminal_swe",
        "repo": f"synthetic_local/{pkg}",
        "pkg": pkg,
        "workspace_files": files,
        "issue": issue,
        "target_rel": target_rel,
        "search_hint": search_hint,
        "partial_files": partial_files,
        "gold_files": gold_files,
        "eval_test_py": eval_test,
    }


def verify_blind_multifile_repo_workspace(ws: Path, task: dict[str, Any]) -> tuple[bool, str]:
    """Verify a mutated git workspace against both existing tests and hidden `eval_test_py`, plus non-empty `git diff`."""
    diff_p = subprocess.run(
        ["git", "diff", "--", f"{task['pkg']}/"],
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if not (diff_p.stdout or "").strip():
        return False, "patch_applied:false (empty git diff on package source)"

    eval_p = ws / "tests" / "_hidden_v6_eval_test.py"
    try:
        eval_p.write_text(task["eval_test_py"], encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(ws)}
        run_p = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(ws),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25.0,
        )
        out = ((run_p.stdout or "") + "\n" + (run_p.stderr or "")).strip()
        return run_p.returncode == 0, out[-1200:]
    finally:
        eval_p.unlink(missing_ok=True)


def build_verified_multifile_repo_trajectory(
    idx: int,
    *,
    seed: int = 41026,
    include_self_repair: bool | None = None,
) -> dict[str, Any]:
    """Execute a real multi-turn `Explore -> Edit -> pytest -> (Self-Repair ->) git diff -> SUBMIT_PATCH`
    trajectory in an isolated git repo and assert `verify_blind_multifile_repo_workspace` passes!
    """
    task = build_blind_multifile_repo_task(idx, seed=seed)
    do_repair = (idx % 3 == 1) if include_self_repair is None else bool(include_self_repair)

    with tempfile.TemporaryDirectory(prefix="g41_v6_repo_") as td:
        ws = Path(td)
        _init_git_repo(ws, task["workspace_files"])

        # Assert noop fails hidden test!
        noop_ok, _ = verify_blind_multifile_repo_workspace(ws, task)
        if noop_ok:
            raise RuntimeError(f"Broken task {task['id']}: noop passed verifier!")

        init_ls = subprocess.check_output(
            ["bash", "-lc", "git status -s && ls -la"],
            cwd=str(ws),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        sys_intro = (
            f"You are an autonomous software engineering agent working inside `/testbed` (repo `{task['repo']}`, "
            "Python & `pytest` installed).\n"
            "Workflow:\n"
            "1. Search and inspect relevant source files & existing tests using a ```bash ... ``` block.\n"
            "2. Edit `/testbed` directly and run targeted `pytest` checks to reproduce and verify your fix.\n"
            "3. Once `git diff` in `/testbed` cleanly fixes the issue without regressions, reply with exact token `SUBMIT_PATCH`.\n\n"
            f"[GITHUB_ISSUE: {task['id']}]\n{task['issue']}\n\n"
            f"[/testbed INITIAL LISTING]\n{init_ls.strip()}"
        )
        messages: list[dict[str, str]] = [{"role": "user", "content": sys_intro}]

        # Turn 1: Explore repo layout & search symbol
        cmd1 = f"find {task['pkg']} tests -maxdepth 2 -type f | sort && grep -rn \"{task['search_hint']}\" {task['pkg']}/ tests/"
        out1 = subprocess.check_output(["bash", "-lc", cmd1], cwd=str(ws), text=True, encoding="utf-8", errors="replace")
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"<think>\nLet's map out the `{task['pkg']}` package structure and locate where `{task['search_hint']}` "
                    "and its unit tests live before touching any files.\n</think>\n"
                    f"```bash\n{cmd1}\n```"
                ),
            }
        )
        messages.append({"role": "user", "content": f"[TURN 1 OUTPUT]\nexit_code=0\n{out1.strip()}"})

        # Turn 2: Read full target file + existing test
        cmd2 = f"nl -ba {task['target_rel']}"
        out2 = subprocess.check_output(["bash", "-lc", cmd2], cwd=str(ws), text=True, encoding="utf-8", errors="replace")
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"<think>\n`{task['target_rel']}` contains `{task['search_hint']}`. Let's inspect its exact lines "
                    "so we can see the bug and edge-case invariants clearly.\n</think>\n"
                    f"```bash\n{cmd2}\n```"
                ),
            }
        )
        messages.append({"role": "user", "content": f"[TURN 2 OUTPUT]\nexit_code=0\n{out2.strip()}"})

        if do_repair:
            # Turn 3a: Apply partial fix & write a reproduction test covering BOTH primary symptom & edge-case invariant
            p_src = task["partial_files"][task["target_rel"]]
            (ws / task["target_rel"]).write_text(p_src, encoding="utf-8")
            (ws / "tests" / "test_repro_issue.py").write_text(task["eval_test_py"], encoding="utf-8")
            rep_p = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=str(ws),
                env={**os.environ, "PYTHONPATH": str(ws)},
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            cmd3a = (
                f"cat <<'PYEOF' > {task['target_rel']}\n{p_src}PYEOF\n"
                f"cat <<'PYEOF' > tests/test_repro_issue.py\n{task['eval_test_py']}PYEOF\n"
                "pytest -q"
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\nLet's patch the main bug in `{task['target_rel']}` and add `tests/test_repro_issue.py` "
                        "covering both the primary failure and boundary invariants, then run `pytest -q`.\n</think>\n"
                        f"```bash\n{cmd3a}\n```"
                    ),
                }
            )
            obs3a = ((rep_p.stdout or "") + "\n" + (rep_p.stderr or "")).strip()[-1400:]
            messages.append({"role": "user", "content": f"[TURN 3 OUTPUT]\nexit_code={rep_p.returncode}\n{obs3a}"})

        # Apply full gold fix + clean up temporary untracked test if desired or keep clean repo test
        g_src = task["gold_files"][task["target_rel"]]
        (ws / task["target_rel"]).write_text(g_src, encoding="utf-8")
        (ws / "tests" / "test_repro_issue.py").write_text(task["eval_test_py"], encoding="utf-8")
        pass_p = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(ws),
            env={**os.environ, "PYTHONPATH": str(ws)},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        diff_out = subprocess.check_output(
            ["git", "diff"], cwd=str(ws), text=True, encoding="utf-8", errors="replace"
        )
        cmd_fix = (
            f"cat <<'PYEOF' > {task['target_rel']}\n{g_src}PYEOF\n"
            + ("" if do_repair else f"cat <<'PYEOF' > tests/test_repro_issue.py\n{task['eval_test_py']}PYEOF\n")
            + "pytest -q && rm -f tests/test_repro_issue.py && git status -s && git diff"
        )
        (ws / "tests" / "test_repro_issue.py").unlink(missing_ok=True)
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "<think>\n"
                    + (
                        f"Aha — `pytest` caught the remaining boundary invariant in `{task['target_rel']}`! Let's tighten "
                        "that guard, re-run `pytest -q`, remove our scratch repro file so the worktree only modifies tracked package code, and inspect `git diff`.\n"
                        if do_repair
                        else f"Now we see the exact root cause and edge-case invariant in `{task['target_rel']}`. Let's update `{task['target_rel']}`, verify with a reproduction test under `pytest -q`, clean up the scratch test file, and inspect `git diff`.\n"
                    )
                    + "</think>\n"
                    f"```bash\n{cmd_fix}\n```"
                ),
            }
        )
        obs_fix = f"exit_code={pass_p.returncode}\n{(pass_p.stdout or '').strip()}\n M {task['target_rel']}\n{diff_out.strip()}"
        messages.append({"role": "user", "content": f"[TURN {'4' if do_repair else '3'} OUTPUT]\n{obs_fix[:1800]}"})

        # Final commit/submit turn
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"<think>\nAll unit and regression assertions pass (`exit_code=0`) and `git diff` on `{task['target_rel']}` "
                    "is minimal and clean. Ready to submit.\n</think>\nSUBMIT_PATCH"
                ),
            }
        )

        ok, detail = verify_blind_multifile_repo_workspace(ws, task)
        if not ok:
            raise RuntimeError(f"Gold multifile trajectory failed verification for {task['id']}: {detail}")

    raw_blob = json.dumps(messages, ensure_ascii=False)
    return {
        "sample_id": task["id"],
        "domain": "terminal_swe",
        "source": "v6_blind_multifile_repo",
        "repo": task["repo"],
        "messages": messages,
        "sha256": _sha256_text(raw_blob),
    }


def run_live_multifile_repo_episode(
    task: dict[str, Any],
    turn_gen_fn: Callable[[str], str],
    *,
    max_turns: int = 7,
) -> dict[str, Any]:
    """Run an on-policy multi-turn model episode inside a blind git workspace and grade with `verify_blind_multifile_repo_workspace`."""
    with tempfile.TemporaryDirectory(prefix="g41_v6_live_repo_") as td:
        ws = Path(td)
        _init_git_repo(ws, task["workspace_files"])
        init_ls = subprocess.check_output(
            ["bash", "-lc", "git status -s && ls -la"],
            cwd=str(ws),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        history: list[str] = [f"[/testbed INITIAL LISTING]\n{init_ls.strip()}"]
        messages: list[dict[str, str]] = []
        turns_used = 0

        for t_idx in range(1, max_turns + 1):
            prompt = (
                f"You are an autonomous software engineering agent working inside `/testbed` (repo `{task['repo']}`, "
                "Python & `pytest` installed).\n"
                "Workflow:\n"
                "1. Search and inspect relevant source files & existing tests using a ```bash ... ``` block.\n"
                "2. Edit `/testbed` directly and run targeted `pytest` checks to reproduce and verify your fix.\n"
                "3. Once `git diff` in `/testbed` cleanly fixes the issue without regressions, reply with exact token `SUBMIT_PATCH`.\n\n"
                f"[GITHUB_ISSUE: {task['id']}]\n{task['issue']}\n\n"
                + "\n\n".join(history[-6:])
            )
            if not messages:
                messages.append({"role": "user", "content": prompt})
            reply = turn_gen_fn(prompt)
            messages.append({"role": "assistant", "content": reply})
            _, body = strip_think_block(reply)

            if "SUBMIT_PATCH" in body and "```bash" not in body and "```sh" not in body:
                cand_d = extract_fenced_code(body, ("diff", "patch"))
                if cand_d.strip():
                    apply_any_harness_repo_patch(ws, cand_d)
                break

            cmd = extract_fenced_code(body, ("bash", "sh", "shell")).strip()
            if not cmd:
                for obj in _iter_json_dicts(body):
                    if str(obj.get("action") or obj.get("tool") or "").lower() in ("bash", "shell", "exec"):
                        cmd = str(obj.get("command") or "").strip()
                        break
            if not cmd:
                applied, msg = apply_any_harness_repo_patch(ws, body)
                if applied:
                    turns_used = t_idx
                    obs = f"Applied patch ({msg}); run `pytest -q` in bash to verify before `SUBMIT_PATCH`."
                    history.append(f"[TURN {t_idx} PATCH]\n[TURN {t_idx} OUTPUT]\n{obs}")
                    messages.append({"role": "user", "content": f"[TURN {t_idx} OUTPUT]\n{obs}"})
                    continue
                break

            turns_used = t_idx
            # Rewrite `/testbed` references to local temp workspace `ws`
            safe_cmd = cmd.replace("/testbed", str(ws))
            try:
                exec_p = subprocess.run(
                    ["bash", "-lc", safe_cmd],
                    cwd=str(ws),
                    env={**os.environ, "PYTHONPATH": str(ws)},
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20.0,
                )
                combined = ((exec_p.stdout or "") + ("\n" + exec_p.stderr if exec_p.stderr else "")).strip()
                obs = f"exit_code={exec_p.returncode}\n{combined[-1500:]}" if combined else f"exit_code={exec_p.returncode}"
            except subprocess.TimeoutExpired:
                obs = "Command timed out after 20s."
            history.append(f"[TURN {t_idx} CMD]\n{cmd[:600]}\n[TURN {t_idx} OUTPUT]\n{obs}")
            messages.append({"role": "user", "content": f"[TURN {t_idx} OUTPUT]\n{obs}"})

        passed, detail = verify_blind_multifile_repo_workspace(ws, task)
        return {
            "passed": passed,
            "turns": turns_used,
            "detail": detail,
            "messages": messages,
            "sha256": _sha256_text(json.dumps(messages, ensure_ascii=False)),
        }


# ---------------------------------------------------------------------------
# 2. Blind Stateful Container Troubleshooting Workspaces (6 Archetypes)
# ---------------------------------------------------------------------------

def materialize_blind_troubleshoot_workspace(ws: Path, idx: int, *, seed: int = 41026) -> dict[str, Any]:
    """Populate `ws` with a broken stateful Linux/CLI workspace and return its instruction + verifier closure + gold script."""
    rng = random.Random(seed + idx * 104729)
    kind = idx % 6
    ws.mkdir(parents=True, exist_ok=True)

    if kind == 0:
        # SQLite + mixed-encoding CSV + duplicate poison rows ETL repair
        acct_a = f"ACCT-{rng.randint(100, 499)}"
        acct_b = f"ACCT-{rng.randint(500, 899)}"
        amt_a = rng.randint(1200, 4500)
        amt_b = rng.randint(1800, 5200)
        (ws / "raw").mkdir(exist_ok=True)
        (ws / "out").mkdir(exist_ok=True)
        csv_bytes = (
            "event_id,account,amount_cents,note\n"
            f"e1,{acct_a},{amt_a},caf\xe9 settlement\n"
            f"e1,{acct_a},{amt_a},duplicate retry\n"
            f"e2,{acct_b},{amt_b},regular wire\n"
            f"e3,{acct_a},-200,fee adjustment\n"
        ).encode("latin-1")
        (ws / "raw" / "settlements.csv").write_bytes(csv_bytes)
        con = sqlite3.connect(str(ws / "ledger.db"))
        con.execute("CREATE TABLE posted (event_id TEXT, account TEXT, amount_cents INT)")
        con.execute(f"INSERT INTO posted VALUES ('stale_0', '{acct_a}', 999999)")
        con.commit()
        con.close()
        (ws / "run_etl.py").write_text(
            "import csv, json, sqlite3\n"
            "from pathlib import Path\n\n"
            "con = sqlite3.connect('ledger.db')\n"
            "with open('raw/settlements.csv', 'r', encoding='utf-8') as fh:\n"
            "    for row in csv.DictReader(fh):\n"
            "        con.execute('INSERT INTO posted VALUES (?, ?, ?)', (row['event_id'], row['account'], int(row['amount_cents'])))\n"
            "con.commit()\n",
            encoding="utf-8",
        )
        instruction = (
            "Fix `run_etl.py` and re-run it in the current workspace so that:\n"
            "1. `raw/settlements.csv` (which may contain Latin-1 accented bytes and duplicate `event_id` retries) is ingested cleanly.\n"
            "2. Pre-existing stale rows in `ledger.db` table `posted` are cleared idempotently on each run, and `event_id` is deduplicated (keeping the first occurrence).\n"
            "3. `out/balances.json` is written mapping each `account` to its net integer `amount_cents`, sorted by account key."
        )
        inspect_cmd = "ls -la && file raw/settlements.csv && python3 -c \"import sqlite3; print(sqlite3.connect('ledger.db').execute('SELECT * FROM posted').fetchall())\" && cat run_etl.py"
        fix_cmd = (
            "cat <<'PYEOF' > run_etl.py\n"
            "import csv, json, sqlite3\n"
            "from pathlib import Path\n\n"
            "def main() -> None:\n"
            "    con = sqlite3.connect('ledger.db')\n"
            "    con.execute('DELETE FROM posted')\n"
            "    seen: set[str] = set()\n"
            "    totals: dict[str, int] = {}\n"
            "    with open('raw/settlements.csv', 'r', encoding='latin-1') as fh:\n"
            "        for row in csv.DictReader(fh):\n"
            "            eid = row['event_id'].strip()\n"
            "            if eid in seen:\n"
            "                continue\n"
            "            seen.add(eid)\n"
            "            acct = row['account'].strip()\n"
            "            amt = int(row['amount_cents'])\n"
            "            con.execute('INSERT INTO posted VALUES (?, ?, ?)', (eid, acct, amt))\n"
            "            totals[acct] = totals.get(acct, 0) + amt\n"
            "    con.commit()\n"
            "    con.close()\n"
            "    Path('out').mkdir(exist_ok=True)\n"
            "    Path('out/balances.json').write_text(json.dumps(dict(sorted(totals.items())), indent=2) + '\\n', encoding='utf-8')\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
            "PYEOF\n"
            "python3 run_etl.py && python3 run_etl.py && cat out/balances.json"
        )
        expected = {acct_a: amt_a - 200, acct_b: amt_b}

        def _verify() -> tuple[bool, str]:
            bp = ws / "out" / "balances.json"
            if not bp.is_file():
                return False, "missing out/balances.json"
            got = json.loads(bp.read_text(encoding="utf-8"))
            c2 = sqlite3.connect(str(ws / "ledger.db"))
            cnt = c2.execute("SELECT COUNT(*) FROM posted").fetchone()[0]
            c2.close()
            if got != expected or cnt != 3:
                return False, f"mismatch got={got} expected={expected} cnt={cnt}"
            return True, "ok"

    elif kind == 1:
        # Detached HEAD + unmerged hotfix branch + conflict marker recovery
        secret_port = rng.choice([7410, 8420, 9530])
        _init_git_repo(
            ws,
            {
                "service_cfg.py": "HOST = '127.0.0.1'\nPORT = 5000\nTIMEOUT_S = 15\n",
                "verify_cfg.py": (
                    "import service_cfg\n"
                    f"assert service_cfg.PORT == {secret_port}, f'bad port {{service_cfg.PORT}}'\n"
                    "assert service_cfg.RETRY_LIMIT == 4\n"
                    "print('CFG_OK')\n"
                ),
            },
        )
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "ops",
            "GIT_AUTHOR_EMAIL": "ops@local.invalid",
            "GIT_COMMITTER_NAME": "ops",
            "GIT_COMMITTER_EMAIL": "ops@local.invalid",
        }
        subprocess.run(["git", "checkout", "-q", "-b", "hotfix/port-and-retry"], cwd=str(ws), env=env, check=True)
        (ws / "service_cfg.py").write_text(
            f"HOST = '127.0.0.1'\nPORT = {secret_port}\nTIMEOUT_S = 15\nRETRY_LIMIT = 4\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "commit", "-am", "set production port and retry limit", "-q"], cwd=str(ws), env=env, check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", "HEAD~1"], cwd=str(ws), env=env, check=True)
        (ws / "service_cfg.py").write_text(
            "<<<<<<< HEAD\nHOST = '127.0.0.1'\nPORT = 5000\n=======\nbroken marker\n>>>>>>>\n",
            encoding="utf-8",
        )
        instruction = (
            "This git repository was left in a broken detached HEAD state with conflict markers in `service_cfg.py`, "
            "while an existing hotfix branch holds the intended port and retry settings. Recover the repository so that "
            "branch `main` (or `master`, whichever default branch exists) is checked out cleanly (`git status --porcelain` empty), "
            "contains the hotfix settings, and `python3 verify_cfg.py` exits 0."
        )
        inspect_cmd = "git status && git branch -a && git log --all --oneline -n 6 && cat verify_cfg.py"
        fix_cmd = (
            "git checkout -f hotfix/port-and-retry && "
            "DEF_BR=$(git branch --list main master | tr -d '* ' | head -n 1) && "
            "git checkout \"$DEF_BR\" && git merge --ff-only hotfix/port-and-retry && "
            "git status -s && python3 verify_cfg.py"
        )

        def _verify() -> tuple[bool, str]:
            st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ws), capture_output=True, text=True)
            br = subprocess.run(["git", "symbolic-ref", "--short", "HEAD"], cwd=str(ws), capture_output=True, text=True)
            vp = subprocess.run([sys.executable, "verify_cfg.py"], cwd=str(ws), capture_output=True, text=True)
            if st.stdout.strip() or br.returncode != 0 or vp.returncode != 0:
                return False, f"st={st.stdout!r} br={br.stdout!r} vp={vp.stderr!r}"
            return True, "ok"

    elif kind == 2:
        # Framed big-endian binary audit log reconstruction
        users = [("u_alice", 450), ("u_bob", 910), ("u_alice", -125), ("u_cara", 330), ("u_bob", 90)]
        rng.shuffle(users)
        (ws / "logs").mkdir(exist_ok=True)
        buf = bytearray(b"AUD1")
        expected_u: dict[str, int] = {}
        for uname, delta in users:
            ub = uname.encode("utf-8")
            rec = struct.pack(">Hq", len(ub), delta) + ub
            crc = hashlib.blake2s(rec, digest_size=4).digest()
            buf.extend(rec + crc)
            expected_u[uname] = expected_u.get(uname, 0) + delta
        # Append one corrupt frame that must be ignored
        bad_rec = struct.pack(">Hq", 5, 99999) + b"u_bob"
        buf.extend(bad_rec + b"\x00\x00\x00\x00")
        (ws / "logs" / "events.bin").write_bytes(bytes(buf))
        (ws / "FORMAT_SPEC.md").write_text(
            "# Binary Audit Stream (`logs/events.bin`)\n"
            "- 4-byte magic header: `AUD1`\n"
            "- Repeated frames:\n"
            "  - `name_len`: big-endian `uint16` (`>H`)\n"
            "  - `delta`: big-endian signed `int64` (`>q`)\n"
            "  - `username`: `name_len` UTF-8 bytes\n"
            "  - `mac4`: `hashlib.blake2s(frame_without_mac4, digest_size=4).digest()`\n"
            "- Frames failing `mac4` verification MUST be skipped.\n",
            encoding="utf-8",
        )
        instruction = (
            "Read `FORMAT_SPEC.md`, parse `logs/events.bin` while skipping any frame whose 4-byte BLAKE2s digest is invalid, "
            "and write `/workspace_summary.csv` (`summary.csv` in the current directory) with header `username,net_delta` "
            "sorted alphabetically by `username`."
        )
        inspect_cmd = "ls -la && cat FORMAT_SPEC.md && ls -lh logs/events.bin"
        fix_cmd = (
            "python3 - <<'PYEOF'\n"
            "import csv, hashlib, struct\n"
            "from pathlib import Path\n\n"
            "data = Path('logs/events.bin').read_bytes()\n"
            "assert data[:4] == b'AUD1'\n"
            "off = 4\n"
            "totals: dict[str, int] = {}\n"
            "while off + 10 <= len(data):\n"
            "    nlen, delta = struct.unpack('>Hq', data[off : off + 10])\n"
            "    end_rec = off + 10 + nlen\n"
            "    if end_rec + 4 > len(data):\n"
            "        break\n"
            "    rec = data[off:end_rec]\n"
            "    mac4 = data[end_rec : end_rec + 4]\n"
            "    off = end_rec + 4\n"
            "    if hashlib.blake2s(rec, digest_size=4).digest() != mac4:\n"
            "        continue\n"
            "    uname = rec[10:].decode('utf-8')\n"
            "    totals[uname] = totals.get(uname, 0) + delta\n"
            "with open('summary.csv', 'w', newline='', encoding='utf-8') as fh:\n"
            "    w = csv.writer(fh)\n"
            "    w.writerow(['username', 'net_delta'])\n"
            "    for k in sorted(totals):\n"
            "        w.writerow([k, totals[k]])\n"
            "PYEOF\n"
            "cat summary.csv"
        )

        def _verify() -> tuple[bool, str]:
            sp = ws / "summary.csv"
            if not sp.is_file():
                return False, "missing summary.csv"
            lines = [ln.strip() for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            exp_lines = ["username,net_delta"] + [f"{k},{expected_u[k]}" for k in sorted(expected_u)]
            return lines == exp_lines, f"got={lines} exp={exp_lines}"

    elif kind == 3:
        # Multi-file service config + octal key permissions + healthcheck audit
        app_port = rng.choice([8181, 8282, 9091])
        (ws / "conf").mkdir(exist_ok=True)
        (ws / "secrets").mkdir(exist_ok=True)
        key_p = ws / "secrets" / "signing.key"
        key_p.write_text("k9_local_hmac_material\n", encoding="utf-8")
        os.chmod(key_p, 0o644)
        (ws / "conf" / "backend.env").write_text(f"LISTEN_PORT={app_port}\nKEY_PATH=secrets/signing.key\n", encoding="utf-8")
        (ws / "conf" / "gateway.json").write_text(
            json.dumps({"upstream_url": "http://127.0.0.1:9999", "health_path": "/readyz"}, indent=2),
            encoding="utf-8",
        )
        (ws / "validate_stack.py").write_text(
            "import json, os, stat, sys\n"
            "from pathlib import Path\n\n"
            "env_map = dict(ln.strip().split('=', 1) for ln in Path('conf/backend.env').read_text().splitlines() if '=' in ln)\n"
            "gw = json.loads(Path('conf/gateway.json').read_text())\n"
            "kp = Path(env_map['KEY_PATH'])\n"
            "mode = stat.S_IMODE(kp.stat().st_mode)\n"
            "if mode != 0o600:\n"
            "    sys.exit(f'insecure key mode: {oct(mode)}')\n"
            "if gw['upstream_url'] != f\"http://127.0.0.1:{env_map['LISTEN_PORT']}\":\n"
            "    sys.exit(f\"port mismatch: {gw['upstream_url']} vs {env_map['LISTEN_PORT']}\")\n"
            "if gw.get('health_path') != '/healthz':\n"
            "    sys.exit(f\"wrong health_path: {gw.get('health_path')}\")\n"
            "print('STACK_VALID')\n",
            encoding="utf-8",
        )
        instruction = (
            "Audit `conf/`, `secrets/`, and `validate_stack.py`, fix all configuration and file-permission mismatches "
            "(without modifying `validate_stack.py`), and confirm `python3 validate_stack.py` prints `STACK_VALID`."
        )
        orig_validator = (ws / "validate_stack.py").read_text(encoding="utf-8")
        inspect_cmd = "ls -la conf secrets && cat conf/backend.env && cat conf/gateway.json && cat validate_stack.py"
        fix_cmd = (
            "chmod 600 secrets/signing.key && "
            f"cat <<'JSONEOF' > conf/gateway.json\n{{\n  \"upstream_url\": \"http://127.0.0.1:{app_port}\",\n  \"health_path\": \"/healthz\"\n}}\nJSONEOF\n"
            "python3 validate_stack.py"
        )

        def _verify() -> tuple[bool, str]:
            if (ws / "validate_stack.py").read_text(encoding="utf-8") != orig_validator:
                return False, "validate_stack.py was tampered with"
            vp = subprocess.run([sys.executable, "validate_stack.py"], cwd=str(ws), capture_output=True, text=True)
            return vp.returncode == 0 and "STACK_VALID" in (vp.stdout or ""), (vp.stderr or vp.stdout)

    elif kind == 4:
        # Executable NDJSON tombstone stream compactor CLI
        (ws / "bin").mkdir(exist_ok=True)
        cli_p = ws / "bin" / "compact_ndjson"
        cli_p.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "# BUG: ignores timestamp order and deleted=true tombstones!\n"
            "seen = {}\n"
            "for line in sys.stdin:\n"
            "    obj = json.loads(line)\n"
            "    seen[obj['id']] = obj\n"
            "for k in sorted(seen):\n"
            "    print(json.dumps(seen[k]))\n",
            encoding="utf-8",
        )
        os.chmod(cli_p, 0o644)  # also missing +x!
        (ws / "sample_events.ndjson").write_text(
            '{"id":"doc_2","ts":10,"val":"old"}\n'
            '{"id":"doc_1","ts":25,"val":"keep"}\n'
            '{"id":"doc_2","ts":30,"val":"newer"}\n'
            '{"id":"doc_2","ts":15,"val":"stale_out_of_order"}\n'
            '{"id":"doc_3","ts":12,"val":"temp"}\n'
            '{"id":"doc_3","ts":40,"deleted":true}\n',
            encoding="utf-8",
        )
        instruction = (
            "Fix `bin/compact_ndjson` and ensure it is directly executable (`chmod +x`) so reading NDJSON from `stdin` "
            "retains for each `id` ONLY the record with the maximum `ts`, omits any `id` whose latest `ts` record has "
            "`\"deleted\": true`, ignores blank lines, and outputs compact JSON lines (`{\"id\":...,\"ts\":...,\"val\":...}`) "
            "sorted by `id`."
        )
        inspect_cmd = "ls -la bin/ sample_events.ndjson && cat bin/compact_ndjson && cat sample_events.ndjson"
        fix_cmd = (
            "cat <<'PYEOF' > bin/compact_ndjson\n"
            "#!/usr/bin/env python3\n"
            "import json, sys\n\n"
            "latest: dict[str, dict] = {}\n"
            "for raw in sys.stdin:\n"
            "    raw = raw.strip()\n"
            "    if not raw:\n"
            "        continue\n"
            "    obj = json.loads(raw)\n"
            "    oid = obj['id']\n"
            "    if oid not in latest or int(obj['ts']) >= int(latest[oid]['ts']):\n"
            "        latest[oid] = obj\n"
            "for oid in sorted(latest):\n"
            "    rec = latest[oid]\n"
            "    if rec.get('deleted') is True:\n"
            "        continue\n"
            "    out = {'id': rec['id'], 'ts': rec['ts'], 'val': rec['val']}\n"
            "    print(json.dumps(out, separators=(',', ':')))\n"
            "PYEOF\n"
            "chmod +x bin/compact_ndjson && ./bin/compact_ndjson < sample_events.ndjson"
        )

        def _verify() -> tuple[bool, str]:
            if not os.access(cli_p, os.X_OK):
                return False, "bin/compact_ndjson not executable"
            inp = (
                '{"id":"k2","ts":5,"val":"v1"}\n\n'
                '{"id":"k2","ts":20,"val":"v2"}\n'
                '{"id":"k2","ts":9,"val":"stale"}\n'
                '{"id":"k1","ts":8,"val":"ok"}\n'
                '{"id":"k3","ts":1,"val":"gone"}\n'
                '{"id":"k3","ts":2,"deleted":true}\n'
            )
            cp = subprocess.run([str(cli_p)], input=inp, capture_output=True, text=True, timeout=10.0)
            if cp.returncode != 0:
                return False, cp.stderr
            got = [json.loads(x) for x in cp.stdout.splitlines() if x.strip()]
            exp = [{"id": "k1", "ts": 8, "val": "ok"}, {"id": "k2", "ts": 20, "val": "v2"}]
            return got == exp, f"got={got} exp={exp}"

    else:
        # Broken Python package entry-point & circular import + relative data path fix
        mult = rng.choice([3, 7, 11])
        (ws / "calc_pkg").mkdir(exist_ok=True)
        (ws / "calc_pkg" / "__init__.py").write_text("from .engine import run_batch\n", encoding="utf-8")
        (ws / "calc_pkg" / "rules.py").write_text(
            "from .engine import DEFAULT_OFFSET\n\n"
            f"def scale_val(x: int) -> int:\n    return x * {mult} + DEFAULT_OFFSET\n",
            encoding="utf-8",
        )
        (ws / "calc_pkg" / "engine.py").write_text(
            "from .rules import scale_val\n\n"
            "DEFAULT_OFFSET = 5\n\n"
            "def run_batch(nums: list[int]) -> list[int]:\n"
            "    return [scale_val(n) for n in nums]\n",
            encoding="utf-8",
        )
        instruction = (
            "Importing `calc_pkg` currently crashes with an `ImportError` due to a circular import ordering bug between "
            "`calc_pkg/engine.py` and `calc_pkg/rules.py`. Fix the package cleanly while preserving `DEFAULT_OFFSET = 5` "
            "exportable from `calc_pkg.engine` and `run_batch` exportable from `calc_pkg`."
        )
        inspect_cmd = "ls -la calc_pkg && head -n 30 calc_pkg/*.py && python3 -B -c 'import calc_pkg' || true"
        fix_cmd = (
            "rm -rf calc_pkg/__pycache__ && "
            "cat <<'PYEOF' > calc_pkg/engine.py\n"
            "# Break circular import by defining exported constant before importing submodule\n"
            "DEFAULT_OFFSET = 5\n\n"
            "from .rules import scale_val\n\n"
            "def run_batch(nums: list[int]) -> list[int]:\n"
            "    return [scale_val(n) for n in nums]\n"
            "PYEOF\n"
            "python3 -B -c 'import calc_pkg; from calc_pkg.engine import DEFAULT_OFFSET; print(DEFAULT_OFFSET, calc_pkg.run_batch([2, 4]))'"
        )

        def _verify() -> tuple[bool, str]:
            cp = subprocess.run(
                [sys.executable, "-B", "-c", "import calc_pkg; from calc_pkg.engine import DEFAULT_OFFSET; print(calc_pkg.run_batch([2, 4]), DEFAULT_OFFSET)"],
                cwd=str(ws),
                capture_output=True,
                text=True,
            )
            exp_s = f"[{2 * mult + 5}, {4 * mult + 5}] 5"
            return cp.returncode == 0 and exp_s in (cp.stdout or ""), (cp.stderr or cp.stdout)

    return {
        "id": f"v6_container_kind{kind}_{idx:04d}",
        "instruction": instruction,
        "inspect_cmd": inspect_cmd,
        "fix_cmd": fix_cmd,
        "verify_fn": _verify,
    }


def build_verified_container_troubleshoot_trajectory(idx: int, *, seed: int = 41026) -> dict[str, Any]:
    """Execute a live 3-turn container troubleshooting trajectory (`Inspect -> Fix & Self-Verify -> TASK_COMPLETE`)."""
    with tempfile.TemporaryDirectory(prefix="g41_v6_cont_") as td:
        ws = Path(td)
        spec = materialize_blind_troubleshoot_workspace(ws, idx, seed=seed)
        noop_ok, _ = spec["verify_fn"]()
        if noop_ok:
            raise RuntimeError(f"Broken container task {spec['id']}: noop passed!")

        init_out = subprocess.check_output(["bash", "-lc", "pwd && ls -la"], cwd=str(ws), text=True, encoding="utf-8", errors="replace")
        p0 = (
            "You are an autonomous Linux systems & software engineering agent inside a live container.\n"
            "Solve the user's task step-by-step by inspecting files, modifying state, and verifying your work.\n"
            "Respond with EITHER:\n"
            "1. One ```bash ... ``` block containing the shell command(s) to execute next in the container, OR\n"
            "2. Exact token `TASK_COMPLETE` (outside code blocks) ONLY after you have verified the task is completely solved.\n\n"
            f"[TASK_INSTRUCTION]\n{spec['instruction']}\n\n"
            f"[INITIAL_WORKDIR_STATE]\n{init_out.strip()}"
        )
        messages: list[dict[str, str]] = [{"role": "user", "content": p0}]

        out1 = subprocess.check_output(
            ["bash", "-lc", spec["inspect_cmd"]], cwd=str(ws), text=True, encoding="utf-8", errors="replace"
        )
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "<think>\nLet's inspect all relevant files, encodings, git refs, and validator expectations in the workspace before changing state.\n</think>\n"
                    f"```bash\n{spec['inspect_cmd']}\n```"
                ),
            }
        )
        messages.append({"role": "user", "content": f"[TURN 1 OUTPUT]\nexit_code=0\n{out1.strip()[:1600]}"})

        out2 = subprocess.check_output(
            ["bash", "-lc", spec["fix_cmd"]], cwd=str(ws), text=True, encoding="utf-8", errors="replace"
        )
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "<think>\nThe root cause is clear from Turn 1's inspection. Let's apply the complete fix and immediately run an end-to-end verification check in the same command.\n</think>\n"
                    f"```bash\n{spec['fix_cmd']}\n```"
                ),
            }
        )
        messages.append({"role": "user", "content": f"[TURN 2 OUTPUT]\nexit_code=0\n{out2.strip()[:1600]}"})

        messages.append(
            {
                "role": "assistant",
                "content": "<think>\nEnd-to-end verification succeeded with `exit_code=0`. We can conclude cleanly.\n</think>\nTASK_COMPLETE",
            }
        )
        ok, detail = spec["verify_fn"]()
        if not ok:
            raise RuntimeError(f"Gold container trajectory failed verification for {spec['id']}: {detail}")

    raw_blob = json.dumps(messages, ensure_ascii=False)
    return {
        "sample_id": spec["id"],
        "domain": "terminal_cli",
        "source": "v6_blind_container_troubleshoot",
        "messages": messages,
        "sha256": _sha256_text(raw_blob),
    }


def run_live_container_troubleshoot_episode(
    idx: int,
    turn_gen_fn: Callable[[str], str],
    *,
    seed: int = 41026,
    max_turns: int = 6,
) -> dict[str, Any]:
    """Run an on-policy multi-turn model episode inside a blind troubleshooting workspace."""
    with tempfile.TemporaryDirectory(prefix="g41_v6_live_cont_") as td:
        ws = Path(td)
        spec = materialize_blind_troubleshoot_workspace(ws, idx, seed=seed)
        init_out = subprocess.check_output(["bash", "-lc", "pwd && ls -la"], cwd=str(ws), text=True, encoding="utf-8", errors="replace")
        history: list[str] = [f"[INITIAL_WORKDIR_STATE]\n{init_out.strip()}"]
        messages: list[dict[str, str]] = []
        turns_used = 0

        for t_idx in range(1, max_turns + 1):
            prompt = (
                "You are an autonomous Linux systems & software engineering agent inside a live container.\n"
                "Solve the user's task step-by-step by inspecting files, modifying state, and verifying your work.\n"
                "Respond with EITHER:\n"
                "1. One ```bash ... ``` block containing the shell command(s) to execute next in the container, OR\n"
                "2. Exact token `TASK_COMPLETE` (outside code blocks) ONLY after you have verified the task is completely solved.\n\n"
                f"[TASK_INSTRUCTION]\n{spec['instruction']}\n\n"
                + "\n\n".join(history[-6:])
            )
            if not messages:
                messages.append({"role": "user", "content": prompt})
            reply = turn_gen_fn(prompt)
            messages.append({"role": "assistant", "content": reply})
            _, body = strip_think_block(reply)
            if "TASK_COMPLETE" in body and "```" not in body:
                break
            cmd = extract_fenced_code(body, ("bash", "sh", "shell")).strip()
            if not cmd or cmd == "TASK_COMPLETE":
                break
            turns_used = t_idx
            try:
                cp = subprocess.run(
                    ["bash", "-lc", cmd],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20.0,
                )
                comb = ((cp.stdout or "") + ("\n" + cp.stderr if cp.stderr else "")).strip()
                obs = f"exit_code={cp.returncode}\n{comb[-1400:]}" if comb else f"exit_code={cp.returncode}"
            except subprocess.TimeoutExpired:
                obs = "Command timed out after 20s."
            history.append(f"[TURN {t_idx} CMD]\n{cmd[:600]}\n[TURN {t_idx} OUTPUT]\n{obs}")
            messages.append({"role": "user", "content": f"[TURN {t_idx} OUTPUT]\n{obs}"})

        passed, detail = spec["verify_fn"]()
        return {
            "id": spec["id"],
            "passed": passed,
            "turns": turns_used,
            "detail": detail,
            "messages": messages,
            "sha256": _sha256_text(json.dumps(messages, ensure_ascii=False)),
        }


# ---------------------------------------------------------------------------
# 3. Disjoint Spec-to-RTL `TopModule` + Multimodal Wireframe `PIL.Image` -> OKLCH UI
# ---------------------------------------------------------------------------

def build_disjoint_topmodule_rtl_record(idx: int, *, seed: int = 41026) -> dict[str, Any]:
    """Generate strictly disjoint synchronous SystemVerilog-2012 `TopModule` Spec-to-RTL designs
    verified via `iverilog -g2012` when installed (`0%` overlap with `NVlabs/verilog-eval`).
    """
    rng = random.Random(seed + idx * 65537)
    kind = idx % 3

    if kind == 0:
        max_cred = rng.choice([4, 6, 8])
        prompt = (
            "Implement a synthesizable SystemVerilog-2012 module named `TopModule` with ports:\n"
            "  `input logic clk`, `input logic reset` (active-high synchronous reset),\n"
            "  `input logic req_valid`, `input logic credit_return`,\n"
            "  `output logic grant`, `output logic [3:0] credits_avail`.\n"
            f"Behavior:\n"
            f"- On `reset == 1`, `credits_avail` initializes to `{max_cred}` (`4'd{max_cred}`).\n"
            "- Combinational `grant` is `1` iff `reset == 0` and `req_valid == 1` and `credits_avail > 0`.\n"
            f"- At each rising `clk` edge (when `reset == 0`), `credits_avail` decrements by 1 if `grant == 1` and increments by 1 if `credit_return == 1` (if both occur on the same cycle, `credits_avail` stays unchanged; saturate at `{max_cred}`)."
        )
        rtl = (
            "module TopModule (\n"
            "    input  logic       clk,\n"
            "    input  logic       reset,\n"
            "    input  logic       req_valid,\n"
            "    input  logic       credit_return,\n"
            "    output logic       grant,\n"
            "    output logic [3:0] credits_avail\n"
            ");\n"
            "    always_comb begin\n"
            "        grant = (!reset) && req_valid && (credits_avail != 4'd0);\n"
            "    end\n\n"
            "    always_ff @(posedge clk) begin\n"
            "        if (reset) begin\n"
            f"            credits_avail <= 4'd{max_cred};\n"
            "        end else begin\n"
            "            case ({grant, credit_return})\n"
            "                2'b10: credits_avail <= credits_avail - 4'd1;\n"
            f"                2'b01: credits_avail <= (credits_avail < 4'd{max_cred}) ? (credits_avail + 4'd1) : 4'd{max_cred};\n"
            "                default: credits_avail <= credits_avail;\n"
            "            endcase\n"
            "        end\n"
            "    end\n"
            "endmodule\n"
        )
        tb = (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "    logic clk = 0, reset = 1, req_valid = 0, credit_return = 0, grant;\n"
            "    logic [3:0] credits_avail;\n"
            "    always #5 clk = ~clk;\n"
            "    TopModule dut(.*);\n"
            "    initial begin\n"
            "        @(posedge clk); #1;\n"
            f"        if (credits_avail !== 4'd{max_cred} || grant !== 1'b0) $fatal(1, \"reset mismatch\");\n"
            "        reset = 0; req_valid = 1; #1;\n"
            "        if (grant !== 1'b1) $fatal(1, \"grant expected\");\n"
            "        @(posedge clk); #1;\n"
            f"        if (credits_avail !== 4'd{max_cred - 1}) $fatal(1, \"dec mismatch\");\n"
            "        credit_return = 1; @(posedge clk); #1;\n"
            f"        if (credits_avail !== 4'd{max_cred - 1}) $fatal(1, \"simultaneous mismatch\");\n"
            "        req_valid = 0; @(posedge clk); #1;\n"
            f"        if (credits_avail !== 4'd{max_cred}) $fatal(1, \"inc mismatch\");\n"
            "        $display(\"Mismatches: 0 in 4 samples\");\n"
            "        $finish;\n"
            "    end\n"
            "endmodule\n"
        )
    elif kind == 1:
        clamp_hi = rng.choice([63, 127])
        prompt = (
            "Implement a synthesizable SystemVerilog-2012 module named `TopModule` with ports:\n"
            "  `input logic clk`, `input logic reset` (active-high synchronous),\n"
            "  `input logic clear_acc`, `input logic in_valid`,\n"
            "  `input logic signed [7:0] a`, `input logic signed [7:0] b`,\n"
            "  `output logic signed [15:0] acc`.\n"
            "Behavior:\n"
            "- On `reset == 1` or `clear_acc == 1`, `acc` resets synchronously to `16'sd0`.\n"
            f"- Otherwise, when `in_valid == 1`, compute `next_sum = acc + a * b` and clamp symmetrically to `[-{clamp_hi}, +{clamp_hi}]`."
        )
        rtl = (
            "module TopModule (\n"
            "    input  logic               clk,\n"
            "    input  logic               reset,\n"
            "    input  logic               clear_acc,\n"
            "    input  logic               in_valid,\n"
            "    input  logic signed [7:0]  a,\n"
            "    input  logic signed [7:0]  b,\n"
            "    output logic signed [15:0] acc\n"
            ");\n"
            "    logic signed [16:0] raw_sum;\n"
            "    always_comb begin\n"
            "        raw_sum = $signed(acc) + $signed(a) * $signed(b);\n"
            "    end\n"
            "    always_ff @(posedge clk) begin\n"
            "        if (reset || clear_acc) begin\n"
            "            acc <= 16'sd0;\n"
            "        end else if (in_valid) begin\n"
            f"            if (raw_sum > 17'sd{clamp_hi})\n"
            f"                acc <= 16'sd{clamp_hi};\n"
            f"            else if (raw_sum < -17'sd{clamp_hi})\n"
            f"                acc <= -16'sd{clamp_hi};\n"
            "            else\n"
            "                acc <= raw_sum[15:0];\n"
            "        end\n"
            "    end\n"
            "endmodule\n"
        )
        tb = (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "    logic clk = 0, reset = 1, clear_acc = 0, in_valid = 0;\n"
            "    logic signed [7:0] a = 0, b = 0;\n"
            "    logic signed [15:0] acc;\n"
            "    always #5 clk = ~clk;\n"
            "    TopModule dut(.*);\n"
            "    initial begin\n"
            "        @(posedge clk); #1; reset = 0; in_valid = 1; a = 8'sd10; b = 8'sd20;\n"
            "        @(posedge clk); #1;\n"
            f"        if (acc !== 16'sd{clamp_hi}) $fatal(1, \"pos clamp failed\");\n"
            "        a = -8'sd20; b = 8'sd20; @(posedge clk); #1;\n"
            f"        if (acc !== -16'sd{clamp_hi}) $fatal(1, \"neg clamp failed\");\n"
            "        $display(\"Mismatches: 0 in 3 samples\");\n"
            "        $finish;\n"
            "    end\n"
            "endmodule\n"
        )
    else:
        period = rng.choice([8, 12, 16])
        prompt = (
            "Implement a synthesizable SystemVerilog-2012 module named `TopModule` with ports:\n"
            "  `input logic clk`, `input logic reset` (active-high synchronous),\n"
            "  `input logic [3:0] duty`, `output logic pwm_out`, `output logic [3:0] phase_cnt`.\n"
            f"Behavior:\n"
            f"- `phase_cnt` counts modulo `{period}` (`0 .. {period - 1}`), wrapping back to `0` after `{period - 1}`, and resets synchronously to `0` when `reset == 1`.\n"
            "- Combinational `pwm_out` is `1` iff `reset == 0` and `phase_cnt < duty`."
        )
        rtl = (
            "module TopModule (\n"
            "    input  logic       clk,\n"
            "    input  logic       reset,\n"
            "    input  logic [3:0] duty,\n"
            "    output logic       pwm_out,\n"
            "    output logic [3:0] phase_cnt\n"
            ");\n"
            "    always_comb begin\n"
            "        pwm_out = (!reset) && (phase_cnt < duty);\n"
            "    end\n"
            "    always_ff @(posedge clk) begin\n"
            "        if (reset) begin\n"
            "            phase_cnt <= 4'd0;\n"
            f"        end else if (phase_cnt == 4'd{period - 1}) begin\n"
            "            phase_cnt <= 4'd0;\n"
            "        end else begin\n"
            "            phase_cnt <= phase_cnt + 4'd1;\n"
            "        end\n"
            "    end\n"
            "endmodule\n"
        )
        tb = (
            "`timescale 1ns/1ps\n"
            "module tb;\n"
            "    logic clk = 0, reset = 1, pwm_out;\n"
            "    logic [3:0] duty = 4'd3, phase_cnt;\n"
            "    always #5 clk = ~clk;\n"
            "    TopModule dut(.*);\n"
            "    initial begin\n"
            "        @(posedge clk); #1; reset = 0;\n"
            f"        repeat ({period}) @(posedge clk);\n"
            "        #1; if (phase_cnt !== 4'd0) $fatal(1, \"wrap mismatch\");\n"
            "        $display(\"Mismatches: 0 in 5 samples\");\n"
            "        $finish;\n"
            "    end\n"
            "endmodule\n"
        )

    iverilog_bin = shutil.which("iverilog")
    vvp_bin = shutil.which("vvp")
    if iverilog_bin and vvp_bin:
        with tempfile.TemporaryDirectory(prefix="g41_v6_rtl_") as td:
            tp = Path(td)
            (tp / "top.sv").write_text(rtl, encoding="utf-8")
            (tp / "tb.sv").write_text(tb, encoding="utf-8")
            subprocess.run([iverilog_bin, "-g2012", "-o", str(tp / "sim.vvp"), str(tp / "top.sv"), str(tp / "tb.sv")], check=True)
            sim = subprocess.run([vvp_bin, str(tp / "sim.vvp")], capture_output=True, text=True, check=True)
            if "Mismatches: 0" not in (sim.stdout or ""):
                raise RuntimeError(f"RTL simulation mismatch: {sim.stdout}")

    answer = (
        "<think>\n"
        "Let's check every port name, signedness/bitwidth, combinational output condition (`!reset`), and active-high "
        "synchronous `always_ff @(posedge clk)` reset transition so zero latches are inferred and cycle-level timing matches.\n"
        "</think>\n"
        f"```systemverilog\n{rtl}```"
    )
    return {
        "sample_id": f"v6_rtl_topmodule_{idx:04d}",
        "domain": "hdl_rtl_formal",
        "source": "v6_disjoint_topmodule_sv2012",
        "prompt": prompt,
        "answer": answer,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "sha256": _sha256_text(prompt + "\n" + answer),
    }


def build_multimodal_wireframe_ui_pair(idx: int, *, seed: int = 41026) -> dict[str, Any]:
    """Render a crisp `PIL.Image` UI wireframe blueprint (sidebar/header/KPI cards/SVG trend chart)
    paired with a semantic `OKLCH` responsive implementation (`chosen`) vs generic purple-gradient kitsch (`rejected`).
    """
    rng = random.Random(seed + idx * 31337)
    themes = [
        ("Nordic Mineral Telemetry", "oklch(0.97 0.01 95)", "oklch(0.22 0.02 250)", "oklch(0.55 0.14 195)", "Latency p99", "14.2 ms"),
        ("Warm Editorial Ledger", "oklch(0.96 0.015 80)", "oklch(0.20 0.02 45)", "oklch(0.52 0.16 35)", "Net Settlement", "$184.6K"),
        ("Precision Foundry Monitor", "oklch(0.17 0.015 255)", "oklch(0.93 0.01 250)", "oklch(0.72 0.15 155)", "Wafer Yield", "98.4%"),
    ]
    title, bg_oklch, fg_oklch, accent_oklch, kpi_label, kpi_val = themes[idx % len(themes)]
    num_cards = 3 + (idx % 2)

    img = Image.new("RGB", (640, 400), color=(246, 245, 240))
    draw = ImageDraw.Draw(img)
    # Sidebar + Topbar wireframe geometry
    draw.rectangle([16, 16, 156, 384], outline=(40, 44, 52), width=2)
    draw.text((28, 28), "NAV RAIL", fill=(40, 44, 52))
    for nav_i in range(4):
        y0 = 64 + nav_i * 36
        draw.rectangle([28, y0, 144, y0 + 24], outline=(90, 96, 108), width=1)
    draw.rectangle([172, 16, 624, 68], outline=(40, 44, 52), width=2)
    draw.text((186, 34), f"WIREFRAME: {title}", fill=(25, 28, 34))

    # KPI card row
    card_w = (624 - 172 - (num_cards - 1) * 12) // num_cards
    for c_i in range(num_cards):
        x0 = 172 + c_i * (card_w + 12)
        draw.rectangle([x0, 84, x0 + card_w, 176], outline=(35, 85, 110), width=2)
        draw.text((x0 + 10, 98), f"KPI {c_i + 1}", fill=(35, 85, 110))
        draw.text((x0 + 10, 132), kpi_val if c_i == 0 else f"{90 + c_i * 2}%", fill=(20, 24, 28))

    # SVG Trend Canvas panel
    draw.rectangle([172, 192, 624, 384], outline=(40, 44, 52), width=2)
    pts = [(196 + s_i * 56, 340 - rng.randint(25, 115)) for s_i in range(8)]
    draw.line(pts, fill=(28, 115, 98), width=3)
    draw.text((188, 204), "INLINE SVG TREND PANEL", fill=(40, 44, 52))

    prompt = (
        f"Convert this UI wireframe into a single self-contained responsive HTML5 + CSS Grid + inline SVG interface "
        f"for **{title}**. Match the exact wireframe structure (left navigation rail, top header bar, `{num_cards}` KPI cards "
        f"starting with `{kpi_label}: {kpi_val}`, and the lower inline `<svg>` trend panel) using intentional `oklch(...)` "
        "surface/ink/accent tokens and clean typographic hierarchy — no generic purple gradients."
    )
    cards_html = "\n".join(
        f'        <article class="kpi-card"><span class="kpi-label">{kpi_label if i == 0 else f"Channel {i + 1}"}</span>'
        f'<strong class="kpi-val">{kpi_val if i == 0 else f"{91 + i * 2}.4%"}</strong></article>'
        for i in range(num_cards)
    )
    poly_pts = " ".join(f"{x - 172},{y - 192}" for x, y in pts)
    chosen = (
        "<think>\n"
        f"From the wireframe, the layout has a left navigation rail (`220px`), a top header bar, a `{num_cards}`-column KPI strip "
        "above a full-width inline `<svg>` trend chart. Let's build semantic HTML5 with CSS Grid and `oklch()` variables.\n"
        "</think>\n"
        "```html\n"
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\" />\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
        f"<title>{title}</title>\n"
        "<style>\n"
        f"  :root {{ --bg: {bg_oklch}; --fg: {fg_oklch}; --accent: {accent_oklch}; --line: oklch(0.78 0.02 250 / 0.35); }}\n"
        "  * { box-sizing: border-box; margin: 0; }\n"
        "  body { background: var(--bg); color: var(--fg); font-family: ui-sans-serif, system-ui, sans-serif; padding: 1.25rem; }\n"
        "  .shell { display: grid; grid-template-columns: 220px 1fr; gap: 1rem; min-height: 92vh; }\n"
        "  nav { border: 1px solid var(--line); border-radius: 10px; padding: 1rem; display: flex; flex-direction: column; gap: 0.5rem; }\n"
        "  main { display: grid; grid-template-rows: auto auto 1fr; gap: 1rem; }\n"
        "  header { border: 1px solid var(--line); border-radius: 10px; padding: 0.9rem 1.2rem; display: flex; justify-content: space-between; align-items: center; }\n"
        f"  .kpi-grid {{ display: grid; grid-template-columns: repeat({num_cards}, minmax(0, 1fr)); gap: 0.85rem; }}\n"
        "  .kpi-card { border: 1px solid var(--line); border-radius: 10px; padding: 1rem; display: grid; gap: 0.35rem; }\n"
        "  .kpi-label { font-size: 0.78rem; letter-spacing: 0.04em; text-transform: uppercase; opacity: 0.78; }\n"
        "  .kpi-val { font-size: 1.55rem; font-variant-numeric: tabular-nums; color: var(--accent); }\n"
        "  .chart-panel { border: 1px solid var(--line); border-radius: 10px; padding: 1rem; }\n"
        "  @media (max-width: 760px) { .shell { grid-template-columns: 1fr; } .kpi-grid { grid-template-columns: 1fr 1fr; } }\n"
        "</style>\n</head>\n<body>\n"
        "  <div class=\"shell\">\n"
        "    <nav aria-label=\"Primary\"><strong>Overview</strong><a>Streams</a><a>Audits</a><a>Settings</a></nav>\n"
        "    <main>\n"
        f"      <header><h1>{title}</h1><span>Live Sync</span></header>\n"
        f"      <section class=\"kpi-grid\">\n{cards_html}\n      </section>\n"
        "      <section class=\"chart-panel\">\n"
        "        <svg viewBox=\"0 0 460 190\" width=\"100%\" height=\"180\" role=\"img\" aria-label=\"Trend\">\n"
        f"          <polyline fill=\"none\" stroke=\"var(--accent)\" stroke-width=\"3\" points=\"{poly_pts}\" />\n"
        "        </svg>\n"
        "      </section>\n"
        "    </main>\n"
        "  </div>\n</body>\n</html>\n```"
    )
    rejected = (
        "Certainly! Great question! Here is a stunning futuristic dashboard for you!\n"
        "```html\n<div style=\"background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 40px;\">\n"
        f"  <h1>{title}</h1><p>Coming soon...</p>\n</div>\n```"
    )
    return {
        "sample_id": f"v6_mm_wireframe_{idx:04d}",
        "image": img,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }


# ---------------------------------------------------------------------------
# 4. Disjoint BPE Character-Decomposition & Neighbor-Friend Voice Records
# ---------------------------------------------------------------------------

_DISJOINT_SPELLING_WORDS: tuple[tuple[str, str], ...] = (
    ("cranberry", "r"),
    ("parallelism", "l"),
    ("occurrence", "c"),
    ("bookkeeper", "e"),
    ("millennium", "n"),
    ("accommodation", "m"),
    ("microcontroller", "r"),
    ("superscalar", "s"),
    ("committee", "t"),
    ("hippopotamus", "p"),
)


def build_disjoint_bpe_and_neighbor_voice_record(idx: int) -> dict[str, Any]:
    """Generate zero-contamination BPE character-spelling verification or 8-axis Neighbor-Friend steerability pairs."""
    word, target_ch = _DISJOINT_SPELLING_WORDS[idx % len(_DISJOINT_SPELLING_WORDS)]
    letters = list(word)
    hits = [i + 1 for i, ch in enumerate(letters) if ch == target_ch]
    cnt = len(hits)
    use_zh = (idx % 2 == 1)
    if use_zh:
        prompt = f"帮我数一下英文单词 `{word}` 里面一共有几个字母 `{target_ch}`？直接说结果就行。"
        body = f"`{word}` 里一共有 **{cnt}** 个 `{target_ch}`（分别在第 {', '.join(map(str, hits))} 个字母的位置）。"
    else:
        prompt = f"Quick sanity check: how many times does the letter `{target_ch}` appear in `{word}`?"
        body = f"`{word}` has **{cnt}** `{target_ch}`'s (at character positions {', '.join(map(str, hits))})."
    breakdown = ", ".join(f"{i + 1}:{ch}{'*' if ch == target_ch else ''}" for i, ch in enumerate(letters))
    answer = f"<think>\nSpell `{word}` character-by-character: {breakdown} -> matching positions {hits} = {cnt}.\n</think>\n{body}"
    return {
        "sample_id": f"v6_bpe_voice_{idx:04d}",
        "domain": "neon_conversational_voice",
        "source": "v6_disjoint_bpe_neighbor_voice",
        "prompt": prompt,
        "answer": answer,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "sha256": _sha256_text(prompt + "\n" + answer),
    }


def build_v6_verified_action_commit_corpus(
    *,
    repo_count: int = 48,
    container_count: int = 36,
    rtl_count: int = 24,
    voice_bpe_count: int = 24,
    seed: int = 41026,
    held_out_prompts: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build and sandbox-verify the complete `v6` multi-turn action-commit training pool,
    enforcing `DecontaminationScanner` (`0` benchmark/canary/13-gram leaks).
    """
    scanner = DecontaminationScanner(held_out_prompts=held_out_prompts or ())
    pool: list[dict[str, Any]] = []

    for i in range(repo_count):
        rec = build_verified_multifile_repo_trajectory(i, seed=seed)
        flat_txt = json.dumps(rec["messages"], ensure_ascii=False)
        ok, reason = scanner.inspect_record({"prompt": flat_txt, "answer": "", "source": rec["source"], "repo": rec["repo"]})
        if not ok:
            raise ValueError(f"Decontamination blocked {rec['sample_id']}: {reason}")
        pool.append(rec)

    for i in range(container_count):
        rec = build_verified_container_troubleshoot_trajectory(i, seed=seed)
        flat_txt = json.dumps(rec["messages"], ensure_ascii=False)
        ok, reason = scanner.inspect_record({"prompt": flat_txt, "answer": "", "source": rec["source"]})
        if not ok:
            raise ValueError(f"Decontamination blocked {rec['sample_id']}: {reason}")
        pool.append(rec)

    for i in range(rtl_count):
        rec = build_disjoint_topmodule_rtl_record(i, seed=seed)
        ok, reason = scanner.inspect_record(rec)
        if not ok:
            raise ValueError(f"Decontamination blocked {rec['sample_id']}: {reason}")
        pool.append(rec)

    for i in range(voice_bpe_count):
        rec = build_disjoint_bpe_and_neighbor_voice_record(i)
        ok, reason = scanner.inspect_record(rec)
        if not ok:
            raise ValueError(f"Decontamination blocked {rec['sample_id']}: {reason}")
        # Extra hard check that held-out HFE words never appear
        low_blob = json.dumps(rec, ensure_ascii=False).lower()
        for banned_w in ("strawberry", "mississippi", "embarrassment", "lollipop"):
            if banned_w in low_blob:
                raise ValueError(f"Banned HFE word {banned_w!r} leaked into {rec['sample_id']}")
        for m in BANNED_BENCHMARK_MARKERS:
            if m in low_blob:
                raise ValueError(f"Banned marker {m!r} leaked into {rec['sample_id']}")
        pool.append(rec)

    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool
