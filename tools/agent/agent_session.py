#!/usr/bin/env python3
"""Drive a model through long multi-step agent sessions over the Anthropic /v1/messages API.

usage: agent_session.py BASE_URL MODEL WORK_DIR [--tasks 1,2,3] [--max-turns 60] [--out FILE]
                        [--metrics CMD] [--drop-thinking] [--max-tokens N] [--dump PREFIX]

It generates a small Python project (a git repository) under WORK_DIR, then gives the model three
tasks of growing size, one conversation each, with tools that really run: list_dir, read_file,
write_file, edit_file and run_shell. Tool commands run in a bubblewrap sandbox with no network and
only the project directory writable. Requests are streamed. A task counts as completed when the
model stops calling tools and the project's own tests plus acceptance tests the model never sees
both pass.

Per turn it records token usage, time to first token, tokens per second, malformed tool calls,
text beside a call, control-token text, empty answers and stalls. --metrics CMD is a shell command
that prints the server's Prometheus metrics (e.g. "curl -s http://HOST:PORT/metrics"); with it each
turn also records how many prompt tokens the server read and how many it took from its cache.
--drop-thinking sends earlier assistant turns back without their thinking blocks, as a client
behind a proxy that strips reasoning would.
"""
import argparse, json, os, re, shutil, subprocess, sys, textwrap, time, urllib.request

MARKERS = re.compile(r"\[/?(?:TOOL_CALLS|THINK|INST|ARGS|MODEL_SETTINGS|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS|IMG|IMG_BREAK|IMG_END)\]|<\[TOOL_CALLS\]>|<\|im_(?:start|end)\|>|</?tool_call>|</?think>")

SYSTEM = ("You are a careful software engineer working in a Python project in the current directory. "
          "Use the tools to inspect files, edit them and run commands. Run the tests before you say you are "
          "done. When the task is complete, reply with a short summary and no tool call.")

TOOLS = [
    {"name": "list_dir", "description": "List the files under a directory of the project (recursive).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "directory, relative to the project root"}}, "required": ["path"]}},
    {"name": "read_file", "description": "Read a text file of the project.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Create or overwrite a text file with the given content.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace one exact occurrence of old_text in a file with new_text.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "run_shell", "description": "Run a shell command in the project root (no network). Tests: python3 -m unittest discover -s tests -v",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
]

FILES = {
"README.md": """# stockroom

A tiny inventory library: items, a JSON-file store, stock movements and text reports.

Run the tests with `python3 -m unittest discover -s tests -v`.
""",
"stockroom/__init__.py": "from .models import Item, Movement\nfrom .store import load_store, save_store, apply_movement, find_items, stock_value\n",
"stockroom/models.py": '''"""Data classes for the stockroom."""
from dataclasses import dataclass, field, asdict


@dataclass
class Item:
    sku: str
    name: str
    quantity: int = 0
    unit_cents: int = 0
    tags: list = field(default_factory=list)
    reorder_level: int = 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(sku=d["sku"], name=d["name"], quantity=int(d.get("quantity", 0)),
                   unit_cents=int(d.get("unit_cents", 0)), tags=list(d.get("tags", [])),
                   reorder_level=int(d.get("reorder_level", 0)))


@dataclass
class Movement:
    sku: str
    delta: int
    reason: str = ""
''',
"stockroom/store.py": '''"""JSON-file store and the operations on it.

Everything here works on a plain dict {"items": {sku: item-dict}, "log": [movement-dict, ...]}.
"""
import json
import os

from .models import Item, Movement


def load_store(path):
    if not os.path.exists(path):
        return {"items": {}, "log": []}
    with open(path) as f:
        data = json.load(f)
    data.setdefault("items", {})
    data.setdefault("log", [])
    return data


def save_store(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def add_item(data, item):
    if item.sku in data["items"]:
        raise ValueError("duplicate sku: " + item.sku)
    data["items"][item.sku] = item.to_dict()


def apply_movement(data, movement):
    """Apply a stock movement. Stock may never go below zero."""
    if movement.sku not in data["items"]:
        raise KeyError(movement.sku)
    item = data["items"][movement.sku]
    new_quantity = item["quantity"] + movement.delta
    if new_quantity <= 0:
        raise ValueError("insufficient stock for " + movement.sku)
    item["quantity"] = new_quantity
    data["log"].append({"sku": movement.sku, "delta": movement.delta, "reason": movement.reason})
    return new_quantity


def find_items(data, text="", tag=None, page=1, per_page=10):
    """Items whose sku or name contains text (case-insensitive), optionally with a tag, sorted by sku."""
    text = text.lower()
    hits = []
    for sku in sorted(data["items"]):
        d = data["items"][sku]
        if text and text not in sku.lower() and text not in d["name"].lower():
            continue
        if tag is not None and tag not in d.get("tags", []):
            continue
        hits.append(Item.from_dict(d))
    start = page * per_page
    return hits[start:start + per_page]


def stock_value(data):
    """Total value of the stock in cents."""
    total = 0
    for d in data["items"].values():
        total += d["quantity"] * d["unit_cents"]
    return total


def history(data, sku):
    return [Movement(m["sku"], m["delta"], m.get("reason", "")) for m in data["log"] if m["sku"] == sku]
''',
"stockroom/report.py": '''"""Plain-text reports."""
from .models import Item
from .store import stock_value


def money(cents):
    return "%d.%02d" % (cents // 100, cents % 100)


def inventory_report(data):
    lines = ["SKU        NAME                  QTY     VALUE"]
    for sku in sorted(data["items"]):
        item = Item.from_dict(data["items"][sku])
        lines.append("%-10s %-20s %4d %9s" % (item.sku, item.name[:20], item.quantity,
                                               money(item.quantity * item.unit_cents)))
    lines.append("TOTAL %s" % money(stock_value(data)))
    return "\\n".join(lines)
''',
"stockroom/cli.py": '''"""Command line: python3 -m stockroom.cli STORE.json COMMAND ARG..."""
import sys

from .models import Item, Movement
from .report import inventory_report
from .store import load_store, save_store, add_item, apply_movement, find_items


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: cli STORE.json add SKU NAME QTY CENTS | move SKU DELTA [REASON] | find TEXT | report")
        return 2
    path, command, args = argv[0], argv[1], argv[2:]
    data = load_store(path)
    if command == "add":
        add_item(data, Item(args[0], args[1], int(args[2]), int(args[3])))
        save_store(path, data)
    elif command == "move":
        apply_movement(data, Movement(args[0], int(args[1]), args[2] if len(args) > 2 else ""))
        save_store(path, data)
    elif command == "find":
        for item in find_items(data, args[0] if args else ""):
            print(item.sku, item.name, item.quantity)
    elif command == "report":
        print(inventory_report(data))
    else:
        print("unknown command: " + command)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
''',
"tests/__init__.py": "",
"tests/test_store.py": '''import os
import tempfile
import unittest

from stockroom.models import Item, Movement
from stockroom.store import load_store, save_store, add_item, apply_movement, find_items, stock_value, history


def sample():
    data = {"items": {}, "log": []}
    for i in range(25):
        add_item(data, Item("SKU%03d" % i, "Widget %d" % i, quantity=i, unit_cents=150,
                            tags=["even"] if i % 2 == 0 else ["odd"]))
    return data


class StoreTest(unittest.TestCase):
    def test_round_trip(self):
        data = sample()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            save_store(path, data)
            self.assertEqual(load_store(path), data)

    def test_duplicate(self):
        data = sample()
        with self.assertRaises(ValueError):
            add_item(data, Item("SKU001", "again"))

    def test_movement(self):
        data = sample()
        self.assertEqual(apply_movement(data, Movement("SKU010", 5, "delivery")), 15)
        self.assertEqual(len(history(data, "SKU010")), 1)

    def test_sell_out_exactly(self):
        data = sample()
        self.assertEqual(apply_movement(data, Movement("SKU010", -10, "sale")), 0)
        with self.assertRaises(ValueError):
            apply_movement(data, Movement("SKU010", -1, "sale"))

    def test_first_page(self):
        data = sample()
        page = find_items(data, "widget", page=1, per_page=10)
        self.assertEqual([i.sku for i in page][:3], ["SKU000", "SKU001", "SKU002"])
        self.assertEqual(len(page), 10)

    def test_last_page(self):
        data = sample()
        self.assertEqual(len(find_items(data, "", page=3, per_page=10)), 5)

    def test_tag(self):
        data = sample()
        self.assertEqual(len(find_items(data, "", tag="even", per_page=100)), 13)

    def test_value(self):
        self.assertEqual(stock_value(sample()), sum(range(25)) * 150)


if __name__ == "__main__":
    unittest.main()
''',
"tests/test_report.py": '''import unittest

from stockroom.models import Item
from stockroom.report import inventory_report, money
from stockroom.store import add_item


class ReportTest(unittest.TestCase):
    def test_money(self):
        self.assertEqual(money(1234), "12.34")
        self.assertEqual(money(5), "0.05")

    def test_report(self):
        data = {"items": {}, "log": []}
        add_item(data, Item("A1", "Bolt", 10, 25))
        add_item(data, Item("B2", "Nut", 4, 10))
        text = inventory_report(data)
        self.assertIn("A1", text)
        self.assertTrue(text.endswith("TOTAL 2.90"))


if __name__ == "__main__":
    unittest.main()
''',
}

TASKS = {
1: {"title": "fix failing tests",
    "prompt": "Some tests in this project fail. Find out why, fix the library code (not the tests) and get the whole "
              "test suite passing.",
    "accept": '''import unittest
from stockroom.models import Item, Movement
from stockroom.store import add_item, apply_movement, find_items


class Accept1(unittest.TestCase):
    def data(self):
        d = {"items": {}, "log": []}
        for i in range(7):
            add_item(d, Item("K%d" % i, "Thing %d" % i, quantity=3))
        return d

    def test_zero_allowed(self):
        d = self.data()
        self.assertEqual(apply_movement(d, Movement("K1", -3)), 0)
        with self.assertRaises(ValueError):
            apply_movement(d, Movement("K1", -1))
        self.assertEqual(d["items"]["K1"]["quantity"], 0)

    def test_pages(self):
        d = self.data()
        self.assertEqual([i.sku for i in find_items(d, page=1, per_page=3)], ["K0", "K1", "K2"])
        self.assertEqual([i.sku for i in find_items(d, page=3, per_page=3)], ["K6"])
        self.assertEqual(find_items(d, page=4, per_page=3), [])
'''},
2: {"title": "feature across three files",
    "prompt": textwrap.dedent("""\
        Add a low-stock feature to this project:

        1. In stockroom/store.py add `low_stock(data)`: the items (as Item objects, sorted by sku) whose quantity is
           less than or equal to their reorder_level, ignoring items whose reorder_level is 0.
        2. In stockroom/report.py add `low_stock_report(data)`: a text report with the header line
           `SKU        NAME                  QTY  REORDER`, then one line per low-stock item formatted with
           `"%-10s %-20s %4d %8d"` (sku, name cut to 20 characters, quantity, reorder_level), and a last line
           `N item(s) to reorder` where N is the count. Also add `low_stock_csv(data)` returning CSV text with the
           header `sku,name,quantity,reorder_level` and one row per low-stock item, using the csv module so names
           with commas are quoted; lines end with "\\n".
        3. In stockroom/cli.py add a `low` command that prints the low-stock report, and `low --csv` that prints the
           CSV. The `add` command must accept an optional sixth argument REORDER_LEVEL.
        4. Add tests for all of this under tests/ and keep the existing tests passing.
        """),
    "accept": '''import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from stockroom.models import Item
from stockroom.store import add_item, low_stock
from stockroom.report import low_stock_report, low_stock_csv
from stockroom import cli


def data():
    d = {"items": {}, "log": []}
    add_item(d, Item("B2", "Nut, hex", 4, 10, reorder_level=4))
    add_item(d, Item("A1", "Bolt", 10, 25, reorder_level=3))
    add_item(d, Item("C3", "A very long washer name indeed", 0, 5, reorder_level=2))
    add_item(d, Item("D4", "Untracked", 0, 5, reorder_level=0))
    return d


class Accept2(unittest.TestCase):
    def test_low_stock(self):
        self.assertEqual([i.sku for i in low_stock(data())], ["B2", "C3"])

    def test_report(self):
        lines = low_stock_report(data()).split("\\n")
        self.assertEqual(lines[0], "SKU        NAME                  QTY  REORDER")
        self.assertEqual(lines[1], "%-10s %-20s %4d %8d" % ("B2", "Nut, hex", 4, 4))
        self.assertEqual(lines[2], "%-10s %-20s %4d %8d" % ("C3", "A very long washer n", 0, 2))
        self.assertEqual(lines[-1], "2 item(s) to reorder")

    def test_csv(self):
        self.assertEqual(low_stock_csv(data()).replace("\\r\\n", "\\n"),
                         'sku,name,quantity,reorder_level\\nB2,"Nut, hex",4,4\\nC3,A very long washer name indeed,0,2\\n')

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            self.assertEqual(cli.main([path, "add", "X1", "Gear", "2", "300", "5"]), 0)
            self.assertEqual(cli.main([path, "add", "X2", "Cog", "9", "300"]), 0)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main([path, "low"]), 0)
            self.assertIn("X1", out.getvalue())
            self.assertNotIn("X2", out.getvalue())
            self.assertIn("1 item(s) to reorder", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main([path, "low", "--csv"]), 0)
            self.assertEqual(out.getvalue().replace("\\r\\n", "\\n").strip(), "sku,name,quantity,reorder_level\\nX1,Gear,2,5")
'''},
3: {"title": "refactor keeping tests green",
    "prompt": textwrap.dedent("""\
        Refactor the storage layer of this project without changing behaviour:

        1. Create stockroom/inventory.py with a class `Inventory` that owns the data. `Inventory(data=None)` starts
           empty when data is None. Methods: `add(item)`, `move(movement)` (returns the new quantity),
           `find(text="", tag=None, page=1, per_page=10)`, `value()`, `history(sku)`, `get(sku)` (an Item, KeyError
           when missing), `__len__` (number of items), `to_dict()` (the plain dict the JSON file holds) and the
           class methods `Inventory.load(path)` and the instance method `save(path)`.
        2. Move the logic out of the module-level functions in stockroom/store.py into the class. The old functions
           (load_store, save_store, add_item, apply_movement, find_items, stock_value, history and any others that
           exist) must stay importable from stockroom.store and keep working on plain dicts, as thin wrappers
           around Inventory, so existing callers and tests keep passing unchanged.
        3. Change stockroom/cli.py and stockroom/report.py so the report functions accept either an Inventory or a
           plain dict, and the CLI uses Inventory.
        4. Add tests/test_inventory.py covering the class. Do not delete or weaken existing tests; all tests pass.
        """),
    "accept": '''import os
import tempfile
import unittest

from stockroom.inventory import Inventory
from stockroom.models import Item, Movement
from stockroom import store
from stockroom.report import inventory_report


class Accept3(unittest.TestCase):
    def inv(self):
        inv = Inventory()
        for i in range(12):
            inv.add(Item("S%02d" % i, "Part %d" % i, quantity=i + 1, unit_cents=100, tags=["t%d" % (i % 3)]))
        return inv

    def test_basics(self):
        inv = self.inv()
        self.assertEqual(len(inv), 12)
        self.assertEqual(inv.get("S03").quantity, 4)
        with self.assertRaises(KeyError):
            inv.get("nope")
        with self.assertRaises(ValueError):
            inv.add(Item("S03", "dup"))
        self.assertEqual(inv.move(Movement("S03", -4, "sale")), 0)
        with self.assertRaises(ValueError):
            inv.move(Movement("S03", -1))
        self.assertEqual([m.delta for m in inv.history("S03")], [-4])
        self.assertEqual(inv.value(), (sum(range(1, 13)) - 4) * 100)
        self.assertEqual([i.sku for i in inv.find("part", page=2, per_page=5)], ["S05", "S06", "S07", "S08", "S09"])
        self.assertEqual(len(inv.find(tag="t0", per_page=50)), 4)

    def test_persistence_and_wrappers(self):
        inv = self.inv()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            inv.save(path)
            again = Inventory.load(path)
            self.assertEqual(again.to_dict(), inv.to_dict())
            data = store.load_store(path)
            self.assertEqual(data, inv.to_dict())
            self.assertEqual(store.stock_value(data), inv.value())
            self.assertEqual(store.apply_movement(data, Movement("S00", 2)), 3)
            self.assertEqual(len(store.find_items(data, "", per_page=100)), 12)
            store.add_item(data, Item("Z9", "New", 1, 1))
            self.assertIn("Z9", data["items"])
        self.assertEqual(len(Inventory.load(os.path.join(d, "missing.json"))), 0)

    def test_report_accepts_both(self):
        inv = self.inv()
        self.assertEqual(inventory_report(inv), inventory_report(inv.to_dict()))
        self.assertTrue(inventory_report(inv).endswith("TOTAL 78.00"))
'''},
}


def sandbox(root, argv, timeout=120, stdin=None):
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache", "--ro-bind", "/etc/alternatives", "/etc/alternatives",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", root, "/work",
           "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8",
           "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--chdir", "/work"] + argv
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=stdin, errors="replace")
        return p.returncode, (p.stdout + p.stderr)
    except subprocess.TimeoutExpired as e:
        return 124, "command timed out after %d s\n%s" % (timeout, ((e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")))


def make_project(root):
    shutil.rmtree(root, ignore_errors=True)
    for rel, text in FILES.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    git = ["git", "-c", "user.name=agent", "-c", "user.email=agent@example.invalid", "-C", root]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "initial"], check=True)


def safe(root, rel):
    path = os.path.realpath(os.path.join(root, rel))
    if path != root and not path.startswith(root + os.sep):
        raise ValueError("path outside the project: " + str(rel))
    return path


def clip(text, n=6000):
    return text if len(text) <= n else text[:n // 2] + "\n... [%d characters cut] ...\n" % (len(text) - n) + text[-n // 2:]


def run_tool(root, name, args):
    try:
        if not isinstance(args, dict):
            return "error: tool input is not an object", True
        if name == "list_dir":
            base = safe(root, args.get("path", "."))
            out = []
            for d, dirs, files in os.walk(base):
                dirs[:] = sorted(x for x in dirs if x not in (".git", "__pycache__"))
                for f in sorted(files):
                    out.append(os.path.relpath(os.path.join(d, f), root))
            return "\n".join(out) or "(empty)", False
        if name == "read_file":
            with open(safe(root, args["path"]), errors="replace") as f:
                return clip(f.read(), 20000), False
        if name == "write_file":
            path = safe(root, args["path"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(args["content"])
            return "wrote %d characters to %s" % (len(args["content"]), args["path"]), False
        if name == "edit_file":
            path = safe(root, args["path"])
            with open(path) as f:
                text = f.read()
            n = text.count(args["old_text"])
            if n != 1:
                return "error: old_text occurs %d times in %s (need exactly 1)" % (n, args["path"]), True
            with open(path, "w") as f:
                f.write(text.replace(args["old_text"], args["new_text"]))
            return "edited " + args["path"], False
        if name == "run_shell":
            code, out = sandbox(root, ["/usr/bin/bash", "-c", args["command"]])
            return "exit code %d\n%s" % (code, clip(out)), False
        return "error: unknown tool " + str(name), True
    except KeyError as e:
        return "error: missing argument %s" % e, True
    except Exception as e:
        return "error: %s: %s" % (type(e).__name__, e), True


def metrics(cmd, settle=False):
    """The server's counters. With settle, wait until it reports no request in flight: it publishes a
    request's counts a moment after the stream ends."""
    if not cmd:
        return None
    if settle:
        for _ in range(40):
            time.sleep(0.15)
            try:
                text = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
            except Exception:
                break
            m = re.search(r"^llamacpp:requests_processing (\S+)", text, re.M)
            if not m or float(m.group(1)) == 0:
                break
    try:
        text = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
        got = {}
        for line in text.splitlines():
            m = re.match(r"llamacpp:(prompt_tokens_total|prompt_tokens_cached_total|tokens_predicted_total) (\S+)", line)
            if m:
                got[m.group(1)] = float(m.group(2))
        return got or None
    except Exception:
        return None


def stream_turn(url, body, stall_s=900):
    """One streamed /v1/messages request. Returns (blocks, stop_reason, usage, stats)."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/messages", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                                  "X-Keep-Reasoning": "1"})
    t0 = time.time()
    blocks, usage, stop = {}, {}, None
    first = None
    last = t0
    max_gap = 0.0
    events = 0
    with urllib.request.urlopen(req, timeout=stall_s) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            kind = ev.get("type")
            if kind == "ping":
                continue
            now = time.time()
            if kind in ("content_block_start", "content_block_delta"):
                if first is None:
                    first = now
                else:
                    max_gap = max(max_gap, now - last)
                last = now
                events += 1
            if kind == "message_start":
                usage.update(ev.get("message", {}).get("usage") or {})
            elif kind == "content_block_start":
                b = dict(ev["content_block"])
                if b.get("type") == "tool_use":
                    b["_json"] = ""
                blocks[ev["index"]] = b
            elif kind == "content_block_delta":
                b, d = blocks.setdefault(ev["index"], {"type": "text", "text": ""}), ev["delta"]
                if d.get("type") == "text_delta":
                    b["text"] = b.get("text", "") + d.get("text", "")
                elif d.get("type") == "thinking_delta":
                    b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
                elif d.get("type") == "signature_delta":
                    b["signature"] = b.get("signature", "") + d.get("signature", "")
                elif d.get("type") == "input_json_delta":
                    b["_json"] = b.get("_json", "") + d.get("partial_json", "")
            elif kind == "message_delta":
                stop = ev.get("delta", {}).get("stop_reason", stop)
                usage.update(ev.get("usage") or {})
            elif kind == "error":
                raise RuntimeError("server error event: " + json.dumps(ev)[:300])
    t1 = time.time()
    return ([blocks[i] for i in sorted(blocks)], stop, usage,
            {"ttft_s": round((first or t1) - t0, 2), "wall_s": round(t1 - t0, 2), "max_gap_s": round(max_gap, 2),
             "gen_s": round(t1 - (first or t1), 2)})


def run_task(a, n, root, log):
    task = TASKS[n]
    messages = [{"role": "user", "content": task["prompt"]}]
    rec = {"task": n, "title": task["title"], "turns": 0, "tool_calls": 0, "malformed_calls": 0, "tool_errors": 0,
           "text_beside_call": 0, "text_after_call": 0, "marker_leaks": 0, "empty": 0, "stalls": 0, "errors": 0,
           "full_reprefills": 0, "peak_input_tokens": 0, "output_tokens": 0, "gen_s": 0.0, "wall_s": 0.0,
           "turn_log": [], "finished": False}
    for turn in range(a.max_turns):
        send = messages
        if a.drop_thinking:
            send = [m if isinstance(m["content"], str) else
                    {"role": m["role"], "content": [b for b in m["content"] if b.get("type") != "thinking"]}
                    for m in messages]
        body = {"model": a.model, "max_tokens": a.max_tokens, "system": SYSTEM, "tools": TOOLS, "messages": send,
                "stream": True}
        before = metrics(a.metrics)
        try:
            blocks, stop, usage, st = stream_turn(a.url, body)
        except Exception as e:
            rec["errors"] += 1
            rec["stalls"] += "timed out" in str(e).lower()
            rec["turn_log"].append({"turn": turn, "error": "%s: %s" % (type(e).__name__, e)})
            print("  turn %d ERROR %s" % (turn, e), file=log, flush=True)
            if rec["errors"] >= 3:
                break
            continue
        after = metrics(a.metrics, settle=True)
        rec["turns"] += 1
        content, results, saw_call, texts_after = [], [], False, 0
        text_all = ""
        for b in blocks:
            if b["type"] == "thinking":
                content.append({k: v for k, v in b.items() if not k.startswith("_")})
                if MARKERS.search(b.get("thinking", "")):
                    rec["marker_leaks"] += 1
                    rec.setdefault("leak_samples", []).append("thinking: " + MARKERS.search(b["thinking"]).group(0))
            elif b["type"] == "text":
                text_all += b.get("text", "")
                if b.get("text"):
                    content.append({"type": "text", "text": b["text"]})
                    if saw_call and b["text"].strip():
                        texts_after += 1
                if MARKERS.search(b.get("text", "")):
                    rec["marker_leaks"] += 1
                    rec.setdefault("leak_samples", []).append(b["text"][max(0, MARKERS.search(b["text"]).start() - 80):][:240])
            elif b["type"] == "tool_use":
                saw_call = True
                rec["tool_calls"] += 1
                bad = False
                try:
                    args = json.loads(b["_json"]) if b["_json"].strip() else (b.get("input") or {})
                except ValueError:
                    args, bad = {"_raw": b["_json"]}, True
                if bad or not isinstance(args, dict) or b.get("name") not in [t["name"] for t in TOOLS]:
                    rec["malformed_calls"] += 1
                if MARKERS.search(json.dumps(args)):
                    rec["marker_leaks"] += 1
                    rec.setdefault("leak_samples", []).append("arguments: " + MARKERS.search(json.dumps(args)).group(0))
                content.append({"type": "tool_use", "id": b["id"], "name": b.get("name"), "input": args if isinstance(args, dict) else {}})
                out, err = ("error: tool input was not valid JSON", True) if bad else run_tool(root, b.get("name"), args)
                rec["tool_errors"] += bool(err)
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": out, **({"is_error": True} if err else {})})
        if saw_call and text_all.strip():
            rec["text_beside_call"] += 1
        rec["text_after_call"] += texts_after
        if not saw_call and not text_all.strip():
            rec["empty"] += 1
        if st["max_gap_s"] > 120:
            rec["stalls"] += 1
        t = {"turn": turn, "stop": stop, "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
             "cache_read": usage.get("cache_read_input_tokens"), "calls": [b.get("name") for b in blocks if b["type"] == "tool_use"],
             "blocks": [b["type"] for b in blocks], **st}
        # Anthropic usage: input_tokens are the tokens not taken from a cache.
        context = (usage.get("input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
        t["context_tokens"] = context
        if before and after:
            # prompt_tokens_total counts tokens the server read, prompt_tokens_cached_total those it reused.
            t["server_read"] = int(after["prompt_tokens_total"] - before["prompt_tokens_total"])
            t["server_cached"] = int(after["prompt_tokens_cached_total"] - before["prompt_tokens_cached_total"])
            # A turn should reuse the whole previous prompt: what it reads is the last output and results.
            prev = rec["turn_log"][-1]["context_tokens"] if rec["turn_log"] else 0
            if prev > 1000 and t["server_cached"] < 0.9 * prev:
                rec["full_reprefills"] += 1
                t["full_reprefill"] = True
        rec["turn_log"].append(t)
        rec["peak_input_tokens"] = max(rec["peak_input_tokens"], context)
        rec["output_tokens"] += usage.get("output_tokens") or 0
        rec["gen_s"] += st["gen_s"]
        rec["wall_s"] += st["wall_s"]
        print("  turn %2d ctx=%s new=%s out=%s read=%s cached=%s ttft=%.1fs %s %s" % (
            turn, context, t["input_tokens"], t["output_tokens"], t.get("server_read"), t.get("server_cached"), st["ttft_s"], stop,
            ",".join(t["calls"]) or repr(text_all[:60])), file=log, flush=True)
        messages.append({"role": "assistant", "content": content or [{"type": "text", "text": ""}]})
        if not saw_call:
            if stop == "max_tokens" or not text_all.strip():
                messages.append({"role": "user", "content": "Continue."})
                continue
            rec["finished"] = True
            break
        messages.append({"role": "user", "content": results})
    if a.dump:
        with open("%s.task%d.json" % (a.dump, n), "w") as f:
            json.dump({"system": SYSTEM, "tools": TOOLS, "messages": messages}, f, indent=1)
    code, out = sandbox(root, ["/usr/bin/python3", "-m", "unittest", "discover", "-s", "tests"])
    rec["own_tests_pass"] = code == 0
    acc = os.path.join(root, "tests", "test_zz_accept.py")
    with open(acc, "w") as f:
        f.write(task["accept"])
    code, out2 = sandbox(root, ["/usr/bin/python3", "-m", "unittest", "tests.test_zz_accept"])
    os.remove(acc)
    rec["accept_pass"] = code == 0
    rec["accept_tail"] = out2.strip().splitlines()[-1:] if out2.strip() else []
    rec["completed"] = bool(rec["finished"] and rec["own_tests_pass"] and rec["accept_pass"])
    rec["tok_per_s"] = round(rec["output_tokens"] / rec["gen_s"], 1) if rec["gen_s"] else None
    git = ["git", "-c", "user.name=agent", "-c", "user.email=agent@example.invalid", "-C", root]
    subprocess.run(git + ["add", "-A"], check=False)
    subprocess.run(git + ["commit", "-q", "-m", "after task %d" % n], check=False)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("work")
    ap.add_argument("--tasks", default="1,2,3")
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--out", default="")
    ap.add_argument("--metrics", default="")
    ap.add_argument("--drop-thinking", action="store_true")
    ap.add_argument("--dump", default="", help="write each task's conversation to DUMP.taskN.json")
    a = ap.parse_args()
    root = os.path.realpath(os.path.join(a.work, "stockroom-project"))
    os.makedirs(a.work, exist_ok=True)
    make_project(root)
    recs = []
    for n in [int(x) for x in a.tasks.split(",")]:
        print("task %d: %s" % (n, TASKS[n]["title"]), flush=True)
        rec = run_task(a, n, root, sys.stdout)
        recs.append(rec)
        print("  -> completed=%s finished=%s own_tests=%s accept=%s turns=%d calls=%d malformed=%d tool_errors=%d "
              "text_beside=%d text_after=%d leaks=%d empty=%d stalls=%d errors=%d reprefills=%d peak_in=%d out=%d %s tok/s wall=%.0fs" % (
                  rec["completed"], rec["finished"], rec["own_tests_pass"], rec["accept_pass"], rec["turns"], rec["tool_calls"],
                  rec["malformed_calls"], rec["tool_errors"], rec["text_beside_call"], rec["text_after_call"], rec["marker_leaks"],
                  rec["empty"], rec["stalls"], rec["errors"], rec["full_reprefills"], rec["peak_input_tokens"], rec["output_tokens"],
                  rec["tok_per_s"], rec["wall_s"]), flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(recs, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
