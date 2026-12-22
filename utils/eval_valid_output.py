"""Score data/qa_dataset/valid_output/*.json (written by train_step_2_3.ipynb).

Each item carries the reference in `answer` and the model output in `gen_answer`.
Reports, per QA type and overall:
  - exact match, token F1, ROUGE-L F (normalized text)
  - the same metrics for a constant "normal ECG" baseline, to show whether the model beats it
  - generation health: empty rate, unique-output rate, share of the most common output (template collapse)

Run from the repo root:
    uv run python -m utils.eval_valid_output
    uv run python -m utils.eval_valid_output --dir data/qa_dataset/valid_output --out runs/valid_metrics.json
"""

import argparse
import glob
import json
import os
import string
from collections import Counter, defaultdict

NORMAL_BASELINE = "Normal ECG. No significant abnormality detected."
PLACEHOLDER_REFS = {"", "<prediction>"}


def normalize_answer(answer):
    # Mirrors the notebook: list answers are joined, capitalized, and terminated with a period.
    if isinstance(answer, list):
        answer = ", ".join(map(str, answer)).capitalize() + "."
    return "" if answer is None else str(answer)


def tokens(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return text.split()


def exact_match(pred, ref):
    return float(tokens(pred) == tokens(ref))


def token_f1(pred, ref):
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def _lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f(pred, ref):
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return float(p == r)
    lcs = _lcs_len(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


METRICS = {"exact": exact_match, "token_f1": token_f1, "rouge_l": rouge_l_f}


def load_items(root):
    items = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        samples = data if isinstance(data, list) else data.get("data", [])
        stem = os.path.splitext(os.path.basename(path))[0]
        for s in samples:
            s.setdefault("type", stem)
            items.append(s)
    return items


def summarize(pairs, gens_all):
    """pairs: list of (pred, ref) with ref already scored; gens_all: all generated strings (for health stats)."""
    out = {"n": len(pairs)}
    for name, fn in METRICS.items():
        out[name] = sum(fn(p, r) for p, r in pairs) / len(pairs) if pairs else float("nan")
    baseline = [(NORMAL_BASELINE, r) for _, r in pairs]
    out["baseline_token_f1"] = sum(token_f1(p, r) for p, r in baseline) / len(baseline) if baseline else float("nan")
    out["baseline_rouge_l"] = sum(rouge_l_f(p, r) for p, r in baseline) / len(baseline) if baseline else float("nan")
    if gens_all:
        counts = Counter(g.strip() for g in gens_all)
        top_text, top_n = counts.most_common(1)[0]
        out["empty_rate"] = sum(not g.strip() for g in gens_all) / len(gens_all)
        out["unique_rate"] = len(counts) / len(gens_all)
        out["top_output_share"] = top_n / len(gens_all)
        out["top_output"] = top_text[:80]
        out["mean_gen_tokens"] = sum(len(tokens(g)) for g in gens_all) / len(gens_all)
    return out


def evaluate(root):
    items = load_items(root)
    if not items:
        raise SystemExit(f"[ERROR] no JSON items found under {root}")

    missing = sum("gen_answer" not in s for s in items)
    by_type = defaultdict(lambda: {"pairs": [], "gens": []})
    all_pairs, all_gens, skipped = [], [], 0

    for s in items:
        if "gen_answer" not in s:
            continue
        pred = str(s["gen_answer"])
        ref = normalize_answer(s.get("answer"))
        all_gens.append(pred)
        by_type[s["type"]]["gens"].append(pred)
        if ref.strip() in PLACEHOLDER_REFS:
            skipped += 1  # open-ended items without a reference answer
            continue
        all_pairs.append((pred, ref))
        by_type[s["type"]]["pairs"].append((pred, ref))

    report = {
        "root": root,
        "items": len(items),
        "missing_gen_answer": missing,
        "scored": len(all_pairs),
        "skipped_no_reference": skipped,
        "overall": summarize(all_pairs, all_gens),
        "by_type": {t: summarize(v["pairs"], v["gens"]) for t, v in sorted(by_type.items())},
    }
    return report


def print_report(report):
    print(f"root: {report['root']}")
    print(f"items: {report['items']}  scored: {report['scored']}  "
          f"skipped (no reference): {report['skipped_no_reference']}  missing gen_answer: {report['missing_gen_answer']}")
    cols = ["n", "exact", "token_f1", "rouge_l", "baseline_token_f1", "empty_rate", "unique_rate", "top_output_share"]
    rows = [("OVERALL", report["overall"])] + list(report["by_type"].items())
    width = max(len(name) for name, _ in rows) + 2
    print("\n" + f"{'type':<{width}}" + "".join(f"{c:>18}" for c in cols))
    for name, m in rows:
        cells = []
        for c in cols:
            v = m.get(c, float("nan"))
            cells.append(f"{v:>18}" if isinstance(v, int) else f"{v:>18.4f}")
        print(f"{name:<{width}}" + "".join(cells))
    top = report["overall"].get("top_output", "")
    if top:
        print(f"\nmost common output ({report['overall']['top_output_share']:.1%} of items): {top!r}")
    print("\nReading it: the model should clearly beat baseline_token_f1 on the labelled types.")
    print("A top_output_share above ~0.2 or unique_rate well below 1 means the model is collapsing to a template.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/qa_dataset/valid_output")
    parser.add_argument("--out", default=None, help="optional path to write the full report as JSON")
    args = parser.parse_args()

    report = evaluate(args.dir)
    print_report(report)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nfull report written to {args.out}")


if __name__ == "__main__":
    main()
