"""Run every method on the same test audio, score them all, and write the README table.

    python compare.py                       run everything (EEMD takes several minutes)
    python compare.py still_peaks gentle    run only these, keep the other results
    python compare.py --table               only write the table again

The processed audio is saved in results/<method>/, so you can listen to it.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one processor core per file: fair timing
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

import make_test_audio as audio
from filters import apply_resonances
from measure import average, score
from wav import read_wav, write_wav

HERE = Path(__file__).parent
SCORES = HERE / "results" / "scores.json"
START, END = "<!-- results:start -->", "<!-- results:end -->"
TIMED = [f"{style}1_mixed" for style in audio.STYLES]

NAMES = {
    "nothing": "Do nothing",
    "static_eq": "Deep static EQ, told the exact frequencies",
    "still_peaks": "Still peaks (method 1)",
    "eemd_remove": "EEMD, remove the still layer",
    "eemd_wobble": "EEMD, wow and flutter on the still layer",
    "elaborate": "Elaborate neural network",
    "combined": "Still peaks, then the elaborate network",
    "gentle": "Still peaks, then the gentle network",
    "gentler": "Gentler neural network",
}


def static_eq(x, items):
    """What an engineer could do who knows every frequency: narrow cuts of 40 dB."""
    freqs = [f for i in items for f in (i["freqs"] if i["type"] == "tone" else [i["freq"]])]
    return apply_resonances(x, [{"freq": f, "gain_db": -40.0, "q": 300.0} for f in freqs], audio.SR)


def run(method, x, items):
    if method == "nothing":
        return x
    if method == "static_eq":  # the only one that is told the answers
        return static_eq(x, items)
    if method == "still_peaks":
        from still_peaks import clean_up
        return clean_up(x, audio.SR)[0]
    if method.startswith("eemd"):
        from eemd import clean_up
        return clean_up(x, audio.SR, wobble=method == "eemd_wobble")[0]
    if method in ("combined", "gentle"):
        x = run("still_peaks", x, items)
    import torch
    import neural
    torch.set_num_threads(1)
    kind = "elaborate" if method == "combined" else method
    if kind not in run.models:
        run.models[kind] = neural.load(kind)
    return neural.clean_up(x, audio.SR, run.models[kind])


run.models = {}


def process(job):
    method, case = job
    folder = HERE / "test_audio"
    x, sr = read_wav(folder / f"{case['name']}.wav")
    clean, _ = read_wav(folder / f"{case['clean_name']}.wav")
    y = run(method, x, case["items"])
    write_wav(HERE / "results" / method / f"{case['name']}.wav", y, sr)
    return score(clean, x, y, sr)


def measure_time(method, cases):
    """Average seconds for 10 seconds of audio, on one processor core, one file at a time."""
    seconds = []
    for case in (c for c in cases if c["name"] in TIMED):
        x, sr = read_wav(HERE / "test_audio" / f"{case['name']}.wav")
        if not seconds:
            run(method, x[: 3 * sr], case["items"])  # load everything first
        start = time.perf_counter()
        run(method, x, case["items"])
        seconds.append((time.perf_counter() - start) * 10 * sr / len(x))
    return float(np.mean(seconds))


def real_time(method, seconds):
    if method == "nothing":
        return "-"
    if method == "static_eq":
        return "Yes, no delay"
    if method == "still_peaks":
        return "Partly: the cuts have no delay, but it must listen to the music first"
    if method in ("combined", "gentle"):
        return "Partly, like still peaks, plus the delay of the network"
    if seconds > 5:
        return f"No, {seconds / 10:.0f}x too slow" if seconds > 10 else "No, too close to the limit"
    if method.startswith("eemd"):
        return "No, it needs the whole file"
    from neural import SR, WINDOW
    return f"Yes, about {1000 * WINDOW / SR:.0f} ms delay"


def tables(cases, results):
    def text(value, digits=1):
        return "-" if value is None else f"{value:.{digits}f}"

    with_problem = [c["name"] for c in cases if c["problem"] != "clean"]
    clean = [c["name"] for c in cases if c["problem"] == "clean"]
    lines = ["| Method | Static removed (%) | Music lost (dB) | Error (dB) | Harm to clean music (dB) "
             "| Time for 10 s of audio | Near real time? |", "|---|---|---|---|---|---|---|"]
    for method in (m for m in NAMES if m in results):
        s = results[method]["scores"]
        mine = [s[n] for n in with_problem]
        harm = average([s[n] for n in clean], "error")
        seconds = results[method]["seconds"]
        shown = "-" if method == "nothing" else f"{seconds:.2f} s" if seconds < 10 else f"{seconds:.0f} s"
        lines.append(f"| {NAMES[method]} | {text(average(mine, 'removed'), 0)} "
                     f"| {text(average(mine, 'lost'))} | {text(average(mine, 'error'))} "
                     f"| {'none' if harm < -99 else text(harm)} | {shown} | {real_time(method, seconds)} |")
    kinds = [p for p in audio.PROBLEMS if p != "clean"]
    lines += ["", "Static removed (%) / error (dB) for each kind of problem:", "",
              "| Method | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 1) + "|"]
    for method in (m for m in NAMES if m in results):
        cells = []
        for kind in kinds:
            s = [results[method]["scores"][c["name"]] for c in cases if c["problem"] == kind]
            cells.append(f"{text(average(s, 'removed'), 0)} / {text(average(s, 'error'))}")
        lines.append(f"| {NAMES[method]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("methods", nargs="*", help=", ".join(NAMES))
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    unknown = set(args.methods) - set(NAMES)
    if unknown:
        parser.error(f"unknown method: {', '.join(sorted(unknown))}")
    answers = HERE / "test_audio" / "answers.json"
    if not answers.exists():
        parser.error("No test audio found. Run: python make_test_audio.py")
    cases = json.loads(answers.read_text(encoding="utf-8"))
    results = json.loads(SCORES.read_text(encoding="utf-8")) if SCORES.exists() else {}

    for method in [] if args.table else args.methods or list(NAMES):
        (HERE / "results" / method).mkdir(parents=True, exist_ok=True)
        seconds = measure_time(method, cases)  # before the others start, so nothing disturbs it
        with ProcessPoolExecutor(args.jobs) as pool:
            scores = list(pool.map(process, [(method, c) for c in cases]))
        results[method] = {"seconds": seconds,
                           "scores": {c["name"]: s for c, s in zip(cases, scores)}}
        SCORES.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"{method}: done, {seconds:.2f} s for 10 s of audio", flush=True)

    table = tables(cases, results)
    print(table)
    readme = HERE / "README.md"
    page = readme.read_text(encoding="utf-8")
    if START in page:
        before, rest = page.split(START, 1)
        after = rest.split(END, 1)[1]
        readme.write_text(f"{before}{START}\n{table}\n{END}{after}", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
