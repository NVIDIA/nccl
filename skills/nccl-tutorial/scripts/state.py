#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#
"""Deterministic state helper for tutorial-nccl.json.

Usage:
  state.py [-f FILE] init
  state.py [-f FILE] status
  state.py [-f FILE] set KEY=VALUE...
  state.py [-f FILE] queue [--path P] [--language L] [FUNCTION...]
  state.py [-f FILE] done FUNCTION
  state.py [-f FILE] complete EXAMPLE [--in-order]

Arguments:
  -f, --file FILE   State path; defaults to tutorial-nccl.json.
  KEY=VALUE         State field assignment; JSON values are parsed when valid.
  FUNCTION          Canonical NCCL function name.
  EXAMPLE           Repository-relative example directory.
  --in-order        Increment the streak instead of starting it.

Output:
  Writes the complete state as one-line JSON to stdout. ``done`` and
  ``complete`` first write a human-readable scoring result. Mutating commands
  validate and save state atomically.

Exit codes:
  0  Success.
  1  Missing, malformed, unsupported, or protected state.
  2  Invalid command-line arguments.
"""
import argparse
import json
import os
import sys

SCHEMA_VERSION = 1
INITIAL_SCORE = 0
INITIAL_STREAK = 0
FUNCTION_POINTS = int("10")
EXAMPLE_POINTS = int("50")
STREAK_STEP = 1
JSON_INDENT = 2

DEFAULT = {"schemaVersion": SCHEMA_VERSION, "introductionCompleted": False, "stage": "bootstrap",
           "mode": None, "sessionPlan": None, "currentExample": None,
           "completedExamples": [], "studiedFunctions": [], "score": INITIAL_SCORE,
           "streak": INITIAL_STREAK}
PROTECTED = {"schemaVersion", "score", "streak", "studiedFunctions", "completedExamples"}
STAGES = {"bootstrap", "intro-read", "intro-check", "lesson", "function-read",
          "function-check", "pattern-check", "code", "build", "run", "result",
          "complete"}
MODES = {None, "run", "build-only", "read-only"}


def validate(s):
    if not isinstance(s, dict):
        raise ValueError("root must be an object")
    missing = set(DEFAULT) - set(s)
    extra = set(s) - set(DEFAULT)
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"unknown fields: {', '.join(sorted(extra))}")
    if type(s["schemaVersion"]) is not int or s["schemaVersion"] != SCHEMA_VERSION:
        raise ValueError("unsupported schemaVersion")
    if type(s["introductionCompleted"]) is not bool:
        raise ValueError("introductionCompleted must be a boolean")
    if not isinstance(s["stage"], str) or s["stage"] not in STAGES:
        raise ValueError("stage is invalid")
    if s["mode"] is not None and (not isinstance(s["mode"], str) or s["mode"] not in MODES):
        raise ValueError("mode is invalid")
    if s["sessionPlan"] is not None and not isinstance(s["sessionPlan"], dict):
        raise ValueError("sessionPlan must be an object or null")
    if isinstance(s["sessionPlan"], dict) and "skipped" in s["sessionPlan"]:
        require_string_list(s["sessionPlan"]["skipped"], "sessionPlan.skipped")
    validate_current_example(s["currentExample"])
    require_string_list(s["completedExamples"], "completedExamples")
    require_string_list(s["studiedFunctions"], "studiedFunctions")
    for field in ("score", "streak"):
        if type(s[field]) is not int or s[field] < 0:
            raise ValueError(f"{field} must be a nonnegative integer")


def require_string_list(value, field):
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")


def validate_current_example(example):
    if example is None:
        return
    if not isinstance(example, dict):
        raise ValueError("currentExample must be an object or null")
    allowed = {"path", "language", "functionsToLearn", "pendingCheck"}
    extra = set(example) - allowed
    if extra:
        raise ValueError(f"unknown currentExample fields: {', '.join(sorted(extra))}")
    for field in ("path", "language", "pendingCheck"):
        if field in example and example[field] is not None and not isinstance(example[field], str):
            raise ValueError(f"currentExample.{field} must be a string or null")
    if "functionsToLearn" in example:
        require_string_list(example["functionsToLearn"], "currentExample.functionsToLearn")


def load(path):
    try:
        with open(path) as f:
            s = json.load(f)
    except FileNotFoundError:
        sys.exit(f"{path}: missing; run init")
    except ValueError as e:
        sys.exit(f"{path}: malformed ({e}); left untouched")
    try:
        validate(s)
    except ValueError as e:
        sys.exit(f"{path}: malformed ({e}); left untouched")
    return s


def save(path, s):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f, indent=JSON_INDENT)
        f.write("\n")
    os.replace(tmp, path)


def status(s):
    print(json.dumps(s))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("-f", "--file", default="tutorial-nccl.json")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("status")
    sub.add_parser("set").add_argument("pairs", nargs="+")
    q = sub.add_parser("queue")
    q.add_argument("--path")
    q.add_argument("--language")
    q.add_argument("names", nargs="*")
    sub.add_parser("done").add_argument("name")
    c = sub.add_parser("complete")
    c.add_argument("example")
    c.add_argument("--in-order", action="store_true")
    a = p.parse_args()

    if a.cmd == "init" and not os.path.exists(a.file):
        save(a.file, DEFAULT)
    s = load(a.file)

    if a.cmd == "set":
        for pair in a.pairs:
            key, _, raw = pair.partition("=")
            try:
                val = json.loads(raw)
            except ValueError:
                val = raw
            top, _, sub_key = key.partition(".")
            if top in PROTECTED:
                sys.exit(f"{top} is managed by done/complete")
            if sub_key:
                s[top] = s.get(top) or {}
                s[top][sub_key] = val
            else:
                s[top] = val
    elif a.cmd == "queue":
        ce = s.get("currentExample") or {}
        if a.path:
            ce["path"] = a.path
        if a.language:
            ce["language"] = a.language
        names = a.names or ce.get("functionsToLearn", [])
        ce["functionsToLearn"] = [n for n in dict.fromkeys(names) if n not in s["studiedFunctions"]]
        s["currentExample"] = ce
    elif a.cmd == "done":
        if a.name in s["studiedFunctions"]:
            print(f"{a.name}: already learned, no points")
        else:
            s["studiedFunctions"].append(a.name)
            s["score"] += FUNCTION_POINTS
            print(f"{a.name}: learned, +{FUNCTION_POINTS}")
        ce = s.get("currentExample")
        if ce:
            ce["functionsToLearn"] = [n for n in ce.get("functionsToLearn", []) if n != a.name]
    elif a.cmd == "complete":
        if a.example in s["completedExamples"]:
            print(f"{a.example}: already completed, no points")
        else:
            s["completedExamples"].append(a.example)
            s["score"] += EXAMPLE_POINTS
            s["streak"] = s["streak"] + STREAK_STEP if a.in_order else STREAK_STEP
            print(f"{a.example}: completed, +{EXAMPLE_POINTS}")
        s["currentExample"] = None

    if a.cmd != "status":
        try:
            validate(s)
        except ValueError as e:
            sys.exit(f"{a.file}: update rejected ({e}); left untouched")
        save(a.file, s)
    status(s)


if __name__ == "__main__":
    main()
