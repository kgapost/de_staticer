"""Cleans the files that "De-Static (offline).lua" asks for, while Reaper goes on.

    python reaper/run_job.py job.txt

Every line of the job is: source, target, file for the removed sound (or nothing), and then
options of clean.py, all with tabs in between. job.txt.status gets one line per finished file:
"ok" or "error" and a message. If job.txt.cancel appears, everything stops.
"""
import argparse
import contextlib
import io
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def watch(cancel):
    while not cancel.exists():
        time.sleep(0.3)
    os._exit(1)


def run(line, models):
    import clean

    source, target, removed, *options = line.split("\t")
    parser = argparse.ArgumentParser()
    clean.add_settings(parser)
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            args = parser.parse_args(options)
            clean.check_settings(parser, args)
    except SystemExit:
        raise ValueError(errors.getvalue().strip().splitlines()[-1].split("error: ")[-1]) from None
    if not args.frozen and args.method not in models:
        models[args.method] = clean.load_model(args.method)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    # Under another name first, so Reaper never sees half a file.
    parts = [Path(p + ".part") if p else None for p in (target, removed)]
    try:
        clean.clean_file(source, *parts, args, models.get(args.method))
        for part, name in zip(parts, (target, removed)):
            if part:
                part.replace(name)
    finally:
        for part in parts:
            if part:
                part.unlink(missing_ok=True)


def main():
    job = Path(sys.argv[1])
    threading.Thread(target=watch, args=(Path(f"{job}.cancel"),), daemon=True).start()
    models = {}
    with open(f"{job}.status", "w", encoding="utf-8", newline="\n") as status:
        for line in job.read_text(encoding="utf-8").splitlines():
            try:
                run(line, models)
                print("ok", file=status, flush=True)
            except Exception as problem:  # whatever it is, Reaper must hear about it
                text = " ".join(f"{type(problem).__name__}: {problem}".split())
                print(f"error {text}", file=status, flush=True)


if __name__ == "__main__":
    main()
