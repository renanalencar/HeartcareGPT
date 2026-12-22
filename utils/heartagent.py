"""HeartAgent data engine (Xie et al., Appendix A) rebuilt on PTB-XL.

Stages, run from the repo root:

    uv run python -m utils.heartagent structure            # Converter: SCP codes -> probability maps
    uv run python -m utils.heartagent images [--workers 8]  # Diversified Image Generator: 12-lead PNGs
    uv run python -m utils.heartagent qa --dry-run          # Multi-task QA Builder (GPT-4o), estimate only
    uv run python -m utils.heartagent qa --limit 20         # live run on the first 20 records (needs OPENAI_API_KEY)

Identity: every record is keyed by its PTB-XL ecg_id. ecg_ids have gaps (21,799 rows, max id 21,837),
so the signal row in records250.npy is stored explicitly as `row`; nothing derives it from the id.

Hospital PDFs (the paper's 12,170 extra reports) are not available here, so this engine covers the
PTB-XL half of Heartcare-400K only.
"""

import argparse
import ast
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.heartagent_prompts import (
    PROMPT_DIAGNOSIS,
    PROMPT_REPORT_PREDICTION,
    PROMPT_RHYTHM,
    PROMPT_WAVEFORM,
)

PTBXL_CSV = "data/ptbxl_database.csv"
SCP_CSV = "data/scp_statements.csv"
SIGNAL_NPY = "data/records250/records250.npy"  # cleaned, 250 Hz, 10 s, rows in ptbxl_database.csv order
OUT_DIR = "data/heartagent"
STRUCTURED_JSON = f"{OUT_DIR}/structured.json"
IMAGE_DIR = "data/img/ptbxl_img"  # matches IMAGE_ROOT + "ptbxl_img/<id>.png" used by train_step_2_3
LM_STUDIO_URL = "http://localhost:1234/v1"  # LM Studio's OpenAI-compatible server


def qa_paths(tag: str) -> tuple[str, str]:
    """One raw cache and one item file per model, so local and GPT-4o results never mix."""
    return f"{OUT_DIR}/qa_raw_{tag}.jsonl", f"{OUT_DIR}/qa_items_{tag}.json"

# PTB-XL lead order in the .hea files; the 6x2 grid matches split_12leads() in train_step_2_3.
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GRID = [["I", "V1"], ["II", "V2"], ["III", "V3"], ["AVR", "V4"], ["AVL", "V5"], ["AVF", "V6"]]
MISC_FLAGS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker"]
PROMPTS = [PROMPT_DIAGNOSIS, PROMPT_WAVEFORM, PROMPT_RHYTHM, PROMPT_REPORT_PREDICTION]
MODEL = "gpt-4o"  # the model named in process/generate_prompt.ipynb


def split_of(strat_fold: int) -> str:
    # PTB-XL's official patient-level folds: 1-8 train, 9 valid, 10 test.
    if strat_fold == 9:
        return "valid"
    if strat_fold == 10:
        return "test"
    return "train"


# ----------------------------------------------------------------------------- Converter
def build_structured() -> list[dict]:
    db = pd.read_csv(PTBXL_CSV, index_col="ecg_id")
    scp = pd.read_csv(SCP_CSV, index_col=0)
    desc = scp["description"] if "description" in scp else scp["SCP-ECG Statement Description"]

    def codes_where(flag: str) -> set[str]:
        return {str(c) for c in scp.index if scp.loc[c, flag] == 1.0}

    cats = {"diagnostic": codes_where("diagnostic"), "waveform": codes_where("form"), "rhythm": codes_where("rhythm")}

    records = []
    for row, (ecg_id, r) in enumerate(db.iterrows()):
        scp_codes = ast.literal_eval(r.scp_codes) if isinstance(r.scp_codes, str) else {}
        item = {
            "ecg_id": int(ecg_id),
            "row": row,
            "filename": f"ptbxl_img/{int(ecg_id):05d}",
            "patient_id": int(r.patient_id),
            "age": None if pd.isna(r.age) else int(r.age),
            "sex": "Male" if int(r.sex) == 0 else "Female",  # PTB-XL coding: 0 = male, 1 = female
            "split": split_of(int(r.strat_fold)),
            "report_raw": None if pd.isna(r.report) else str(r.report),
        }
        for name, allowed in cats.items():
            item[name] = {
                str(desc[code]).lower(): float(p)
                for code, p in scp_codes.items()
                if code in allowed and float(p) > 0
            }
        item["misc"] = [
            flag.replace("_", " ") for flag in MISC_FLAGS if not pd.isna(r[flag]) and str(r[flag]).strip()
        ]
        records.append(item)
    return records


def cmd_structure(_args) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    records = build_structured()
    with open(STRUCTURED_JSON, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    n_dx = sum(bool(r["diagnostic"]) for r in records)
    n_wf = sum(bool(r["waveform"]) for r in records)
    n_rh = sum(bool(r["rhythm"]) for r in records)
    splits = pd.Series([r["split"] for r in records]).value_counts().to_dict()
    print(f"[structure] {len(records)} records -> {STRUCTURED_JSON}")
    print(f"[structure] with diagnosis {n_dx}, waveform {n_wf}, rhythm {n_rh}; splits {splits}")


# ----------------------------------------------------------------------- Image generator
def render_record(args):
    """Render one record's 12 leads as a clinical-style grid PNG. Runs in a worker process."""
    ecg_id, signal, out_path = args
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lead_idx = {name: i for i, name in enumerate(LEADS)}
    t = np.arange(signal.shape[1]) / 250.0
    lo, hi = float(signal.min()), float(signal.max())
    pad = max(0.25, 0.08 * (hi - lo))
    fig, axes = plt.subplots(6, 2, figsize=(12, 9), dpi=100, facecolor="white")
    for r, row in enumerate(GRID):
        for c, name in enumerate(row):
            ax = axes[r, c]
            ax.set_facecolor("white")
            ax.set_xlim(0, t[-1])
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(np.arange(0, 10.01, 0.2), minor=True)
            ax.set_yticks(np.arange(np.floor(lo), np.ceil(hi) + 0.5, 0.5), minor=True)
            ax.grid(which="minor", color="#f2b8b8", linewidth=0.4)
            ax.grid(which="major", visible=False)
            ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
            ax.plot(t, signal[lead_idx[name]], color="black", linewidth=0.6)
            ax.text(0.1, hi + pad * 0.6, name, fontsize=9, va="top")
            for s in ax.spines.values():
                s.set_visible(False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, hspace=0.12, wspace=0.04)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return ecg_id


def cmd_images(args) -> None:
    os.makedirs(IMAGE_DIR, exist_ok=True)
    signals = np.load(SIGNAL_NPY, mmap_mode="r")
    records = build_structured()
    if args.limit:
        records = records[: args.limit]
    jobs = []
    for r in records:
        out = f"{IMAGE_DIR}/{r['ecg_id']:05d}.png"
        if not os.path.exists(out):  # resumable
            jobs.append((r["ecg_id"], np.array(signals[r["row"]], dtype=np.float32), out))
    print(f"[images] {len(records)} records, {len(jobs)} to render -> {IMAGE_DIR}")
    with Pool(args.workers) as pool:
        for _ in tqdm(pool.imap_unordered(render_record, jobs, chunksize=16), total=len(jobs)):
            pass
    print(f"[images] done. files present: {len(os.listdir(IMAGE_DIR))}")


# ------------------------------------------------------------------------- QA builder
def user_message(r: dict, idx: int) -> str:
    """Mirror generate_user() in process/generate_prompt.ipynb."""
    msg = f"\n- age: {r['age']}\n- gender: {r['sex']}"
    if idx == 0:
        msg += f"\n- diagnosis_type: {json.dumps(r['diagnostic'], ensure_ascii=False)}\n"
    elif idx == 1:
        msg += f"\n- waveform: {json.dumps(r['waveform'], ensure_ascii=False)}\n"
    elif idx == 2:
        msg += f"\n- rhythm: {json.dumps(r['rhythm'], ensure_ascii=False)}\n"
    else:
        msg += (
            f"\n- diagnosis_type: {json.dumps(r['diagnostic'], ensure_ascii=False)}"
            f"\n- waveform: {json.dumps(r['waveform'], ensure_ascii=False)}"
            f"\n- rhythm: {json.dumps(r['rhythm'], ensure_ascii=False)}"
            f"\n- n_seconds: {random.Random(r['ecg_id']).choice([2, 3, 4])}\n"
        )
    return msg


def parse_items(text: str) -> list[dict]:
    """Mirror parse_model_response() in the notebook, with the list-of-dicts check kept."""
    # Reasoning models (e.g. Qwen3 in thinking mode) prefix their answer with a <think> block.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
        return parsed
    return []


def validate_item(item: dict) -> bool:
    """Structural checks: required keys, and for closed-QA the four-option format from Figure 7."""
    if not all(k in item for k in ("type", "question", "answer")):
        return False
    if item["type"].endswith("ClosedQA"):
        q, a = item["question"], item["answer"]
        labels = [f"{L}:" for L in "ABCD"]
        if not all(lbl in q for lbl in labels):
            return False
        return a[:2] in [f"{L}:" for L in "ABCD"]
    return True


def estimate_cost(records: list[dict], model_price=(2.50, 10.00)) -> None:
    """Rough token estimate (chars/4). Replace with real usage after a --limit run."""
    in_tok = out_tok = 0
    for r in records:
        for idx, prompt in enumerate(PROMPTS):
            in_tok += (len(prompt) + len(user_message(r, idx))) / 4
            out_tok += 900 if idx == 3 else 450  # output guess: two items, the report is the long one
    usd = in_tok / 1e6 * model_price[0] + out_tok / 1e6 * model_price[1]
    print(f"[qa] calls: {len(records) * len(PROMPTS)}  est. input tokens: {in_tok/1e6:.1f}M  "
          f"output: {out_tok/1e6:.1f}M  est. cost (gpt-4o list price): ${usd:,.0f}")
    print("[qa] the output-token figure is a guess; a --limit run gives real usage to replace it")


def call_llm(client, model: str, system: str, user: str) -> tuple[str, dict]:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    usage = {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}
    return resp.choices[0].message.content, usage


def load_done(raw_path: str) -> set[tuple[int, int]]:
    done = set()
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done.add((rec["ecg_id"], rec["prompt_idx"]))
    return done


def cmd_qa(args) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    records = build_structured()
    if args.limit:
        records = records[: args.limit]
    if args.dry_run:
        estimate_cost(records)
        return

    from dotenv import load_dotenv
    from openai import OpenAI  # imported only for live runs

    load_dotenv()  # reads OPENAI_API_KEY from .env, as the training notebook does for HF_TOKEN
    if args.base_url:
        # Local OpenAI-compatible server (LM Studio): it ignores the key, but the client needs one.
        client = OpenAI(base_url=args.base_url, api_key=os.environ.get("LM_STUDIO_API_KEY", "lm-studio"))
        model = args.model
    else:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("OPENAI_API_KEY is not set. Add it to .env (not committed) and rerun.")
        client = OpenAI(api_key=key)
        model = args.model or MODEL

    tag = args.tag or model.replace("/", "_")
    raw_path, items_path = qa_paths(tag)
    done = load_done(raw_path)
    jobs = [(r, i) for r in records for i in range(len(PROMPTS)) if (r["ecg_id"], i) not in done]
    print(f"[qa] model={model} tag={tag}: {len(jobs)} calls to make ({len(done)} already cached in {raw_path})")

    def work(job):
        r, i = job
        text, usage = call_llm(client, model, PROMPTS[i], user_message(r, i))
        return r["ecg_id"], i, text, usage

    t0 = time.time()
    with open(raw_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(args.concurrency) as pool:
        futures = [pool.submit(work, j) for j in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            ecg_id, i, text, usage = fut.result()
            out.write(json.dumps({"ecg_id": ecg_id, "prompt_idx": i, "text": text, "usage": usage},
                                 ensure_ascii=False) + "\n")
            out.flush()
    elapsed = time.time() - t0
    if jobs:
        print(f"[qa] {len(jobs)} calls in {elapsed/60:.1f} min ({elapsed/len(jobs):.1f} s per call wall-clock)")

    _report_usage(raw_path)

    assemble_qa(records, raw_path, items_path)


def _report_usage(raw_path: str) -> None:
    """Average measured tokens per call per prompt type, to replace the dry-run guess."""
    sums = {i: [0, 0, 0] for i in range(len(PROMPTS))}
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            u = rec.get("usage")
            if u:
                s = sums[rec["prompt_idx"]]
                s[0] += u["prompt_tokens"]; s[1] += u["completion_tokens"]; s[2] += 1
    for i, (pin, pout, n) in sums.items():
        if n:
            print(f"[qa] prompt {i}: {n} calls, avg in {pin/n:.0f} / out {pout/n:.0f} tokens")


def assemble_qa(records: list[dict], raw_path: str, items_path: str) -> None:
    """Turn cached raw responses into QA items with ecg_id/row/split attached."""
    by_id = {r["ecg_id"]: r for r in records}
    items, rejected = [], 0
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["ecg_id"] not in by_id:
                continue
            src = by_id[rec["ecg_id"]]
            for it in parse_items(rec["text"]):
                if not validate_item(it):
                    rejected += 1
                    continue
                items.append({
                    **it,
                    "ecg_id": src["ecg_id"],
                    "filename": src["filename"],
                    "row": src["row"],
                    "split": src["split"],
                    "label": ["signal"],
                })
    with open(items_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    print(f"[qa] {len(items)} items -> {items_path} (rejected by validation: {rejected})")


# ----------------------------------------------------------------- Template QA builder
# No model calls. Closed-QA follows Figure 7 of the paper; open-QA answers and question wording
# come from Table 9; reports are assembled from the structured labels.
TEMPLATE_OUT = f"{OUT_DIR}/template_items.json"
NORMAL = "No abnormality detected"
TEMPLATE_CATS = {  # name in QA_TYPES, structured field, closed question wording, open question wording
    "Diagnosis": ("diagnostic", "which diagnosis is most likely?",
                  ["Given the ECG finding, please work through its features and classify the right shape and structure.",
                   "Through meticulous examination of the patient's ECG sequence, please accurately determine the diagnosis that best defines it."]),
    "Waveform": ("waveform", "which waveform abnormality is most likely?",
                 ["Assign the waveform associated with the ECG characteristic.",
                  "Given the ECG finding, please work through its features and classify the right shape and structure."]),
    "Rhythm": ("rhythm", "which rhythm abnormality is most likely?",
               ["What rhythm does the given ECG characteristic from the patient exhibit?",
                "What pattern and timing does ECG interpretation exhibit?"]),
}
# Table 9 answer wording
POSITIVE_ANSWERS = [
    "Based on the ECG pattern, after thorough examination, the form is classified as {condition}.",
    "The diagnostic classification observed in the given ECG observation suggests a evident link to suggestive of {condition}.",
    "After systematic analysis, the ECG evaluation is classified as {condition}.",
    "Clinical findings from this ECG assessment reinforce the presence of {condition} as an evident outcome.",
    "The ECG signal shows evidence of {condition}.",
]
NEGATIVE_ANSWERS = [
    "All leads demonstrate physiological waveforms, and the overall conclusion is a normal ECG.",
    "Standard diagnostic criteria confirm that the signal is entirely normal, with no pathological findings.",
    "No evidence of ST-segment elevation, depression, or T-wave inversions.",
    "Healthy cardiac activity.",
    "Heart rate is regular, with consistent P-P and R-R intervals.",
]
REPORT_QUESTIONS = [
    "Please provide a comprehensive ECG interpretation for this {subject}.",
    "Produce a detailed ECG analysis for this {subject}.",
    "Generate a standardized ECG assessment report for this {subject}.",
]
FORECAST_QUESTION = "Predict the cardiac electrical activity in the next {n} seconds."


def subject(r: dict) -> str:
    sex = r["sex"].lower()
    return f"{r['age']}-year-old {sex} patient" if r["age"] is not None else f"{sex} patient"


PTBXL_NORMAL = "normal ecg"  # PTB-XL's own label for a normal tracing; folded into NORMAL


def findings(d: dict) -> dict:
    """Non-normal labels only; PTB-XL's 'normal ecg' is handled as the Normal option."""
    return {k: p for k, p in d.items() if k != PTBXL_NORMAL and p > 0}


def label_pool(records: list[dict], field: str) -> list[str]:
    return sorted({k for r in records for k in findings(r[field])})


def closed_item(r: dict, cat: str, field: str, pool: list[str], rnd: random.Random) -> dict:
    """Figure 7: pick the top diagnosis at >=60; if none, the correct answer is the normal option.
    Distractors never overlap with any label in the record, regardless of probability."""
    _, closed_q, _ = TEMPLATE_CATS[cat]
    d = findings(r[field])
    above = [(p, k) for k, p in d.items() if p >= 60]
    correct = max(above)[1] if above else NORMAL
    own = set(d)
    candidates = [k for k in pool if k not in own and k != correct and k != NORMAL]
    n_pool = 3 if correct == NORMAL else 2  # when the correct answer is a finding, Normal is a distractor
    distractors = rnd.sample(candidates, n_pool)
    if correct != NORMAL:
        distractors.append(NORMAL)
    options = [correct] + distractors
    rnd.shuffle(options)
    letters = "ABCD"
    opt_text = "; ".join(f"{letters[i]}: {o}" for i, o in enumerate(options))
    answer = f"{letters[options.index(correct)]}: {correct}"
    question = f"Based on the ECG signal of a {subject(r)}, {closed_q} {opt_text}"
    return {"type": f"{cat}ClosedQA", "question": question, "answer": answer}


def open_item(r: dict, cat: str, field: str, rnd: random.Random) -> dict:
    _, _, open_qs = TEMPLATE_CATS[cat]
    d = findings(r[field])
    positives = sorted(k for k, p in d.items() if p >= 60)
    if positives:
        condition = " and ".join(positives)
        answer = rnd.choice(POSITIVE_ANSWERS).format(condition=condition)
    else:
        answer = rnd.choice(NEGATIVE_ANSWERS)
    question = f"Considering the ECG of a {subject(r)}. {rnd.choice(open_qs)}"
    return {"type": f"{cat}OpenQA", "question": question, "answer": answer}


def report_item(r: dict, rnd: random.Random) -> dict:
    def listed(field: str) -> str:
        pos = sorted(k for k, p in findings(r[field]).items() if p >= 60)
        return ", ".join(pos) if pos else NORMAL.lower()

    misc = ", ".join(r["misc"]) if r["misc"] else "none"
    answer = (
        f"Diagnosis: {listed('diagnostic')}. "
        f"Waveform: {listed('waveform')}. "
        f"Rhythm: {listed('rhythm')}. "
        f"Other features: {misc}."
    )
    question = rnd.choice(REPORT_QUESTIONS).format(subject=subject(r))
    return {"type": "ReportGeneration", "question": question, "answer": answer}


def forecast_item(r: dict, rnd: random.Random) -> dict:
    n = rnd.choice([2, 3, 4])
    # The answer is the signal segment itself; the trainer's Beat forecast head produces it.
    return {"type": "SignalForecasting", "question": FORECAST_QUESTION.format(n=n), "answer": "<prediction>",
            "n_seconds": n}


def cmd_templates(args) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    all_records = build_structured()
    # Distractor pools come from the whole dataset, so a --limit test sees the same options as a full run.
    pools = {cat: label_pool(all_records, field) for cat, (field, _, _) in TEMPLATE_CATS.items()}
    records = all_records[: args.limit] if args.limit else all_records
    final, rejected = [], 0
    for r in records:
        made = []
        for cat, (field, _, _) in TEMPLATE_CATS.items():
            rnd = random.Random(f"{r['ecg_id']}-{cat}")
            made.append(closed_item(r, cat, field, pools[cat], rnd))
            made.append(open_item(r, cat, field, rnd))
        rnd = random.Random(f"{r['ecg_id']}-report")
        made.append(report_item(r, rnd))
        made.append(forecast_item(r, rnd))
        for it in made:  # identity attached per item, so a rejected item cannot shift other records
            if not validate_item(it):
                rejected += 1
                continue
            final.append({**it, "ecg_id": r["ecg_id"], "filename": r["filename"], "row": r["row"],
                          "split": r["split"], "label": ["signal"]})
    with open(TEMPLATE_OUT, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    from collections import Counter
    print(f"[templates] {len(final)} items for {len(records)} records -> {TEMPLATE_OUT} (rejected: {rejected})")
    print("[templates] by type:", dict(Counter(i["type"] for i in final)))


# --------------------------------------------------------------------------- Demo
DEMO_DIR = f"{OUT_DIR}/demo"


def record_items(r: dict, pools: dict) -> list[dict]:
    """The eight items for one record, built with the same seeds and order as cmd_templates."""
    made = []
    for cat, (field, _, _) in TEMPLATE_CATS.items():
        rnd = random.Random(f"{r['ecg_id']}-{cat}")
        made.append(closed_item(r, cat, field, pools[cat], rnd))
        made.append(open_item(r, cat, field, rnd))
    rnd = random.Random(f"{r['ecg_id']}-report")
    made.append(report_item(r, rnd))
    made.append(forecast_item(r, rnd))
    return [it for it in made if validate_item(it)]


def cmd_demo(args) -> None:
    all_records = build_structured()
    by_id = {r["ecg_id"]: r for r in all_records}
    if args.ecg_id not in by_id:
        raise SystemExit(f"ecg_id {args.ecg_id} is not in ptbxl_database.csv")
    r = by_id[args.ecg_id]
    pools = {cat: label_pool(all_records, field) for cat, (field, _, _) in TEMPLATE_CATS.items()}

    # 1. Converter output
    print(f"ECG {r['ecg_id']:05d}  (row {r['row']}, patient {r['patient_id']}, split {r['split']})")
    print(f"Subject: {subject(r)}")
    print("\n[1] Structured labels (probability per label)")
    for name in ("diagnostic", "waveform", "rhythm"):
        vals = ", ".join(f"{k} {v:.0f}" for k, v in sorted(r[name].items(), key=lambda kv: -kv[1])) or "none"
        print(f"  {name:<10} {vals}")
    print(f"  misc       {', '.join(r['misc']) or 'none'}")

    # 2. Image
    os.makedirs(DEMO_DIR, exist_ok=True)
    img = f"{IMAGE_DIR}/{r['ecg_id']:05d}.png"
    if not os.path.exists(img):
        signals = np.load(SIGNAL_NPY, mmap_mode="r")
        img = f"{DEMO_DIR}/{r['ecg_id']:05d}.png"
        render_record((r["ecg_id"], np.array(signals[r["row"]], dtype=np.float32), img))
    print(f"\n[2] 12-lead image: {img}")

    # 3. Items
    items = record_items(r, pools)
    print(f"\n[3] QA items ({len(items)})")
    for it in items:
        print(f"  [{it['type']}]")
        print(f"    Q: {it['question']}")
        print(f"    A: {it['answer']}")

    # Consistency with the full template run, if it has been produced
    if os.path.exists(TEMPLATE_OUT):
        with open(TEMPLATE_OUT, encoding="utf-8") as f:
            full = [x for x in json.load(f) if x["ecg_id"] == r["ecg_id"]]
        key = lambda x: (x["type"], x["question"], x["answer"])
        print(f"\nMatches {TEMPLATE_OUT}: {[key(x) for x in full] == [key(x) for x in items]}")

    out = f"{DEMO_DIR}/{r['ecg_id']:05d}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ecg_id": r["ecg_id"], "labels": {k: r[k] for k in ("diagnostic", "waveform", "rhythm", "misc")},
                   "image": img, "items": items}, f, ensure_ascii=False, indent=1)
    print(f"\nSaved: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("structure").set_defaults(fn=cmd_structure)
    pt = sub.add_parser("templates", help="closed/open QA, reports and forecasts from templates (no model)")
    pt.add_argument("--limit", type=int, default=0)
    pt.set_defaults(fn=cmd_templates)
    pd_ = sub.add_parser("demo", help="show one record end to end: labels, image, QA items")
    pd_.add_argument("--ecg-id", type=int, required=True)
    pd_.set_defaults(fn=cmd_demo)
    pi = sub.add_parser("images")
    pi.add_argument("--workers", type=int, default=8)
    pi.add_argument("--limit", type=int, default=0)
    pi.set_defaults(fn=cmd_images)
    pq = sub.add_parser("qa")
    pq.add_argument("--dry-run", action="store_true")
    pq.add_argument("--limit", type=int, default=0)
    pq.add_argument("--concurrency", type=int, default=8)
    pq.add_argument("--base-url", default="", help=f"OpenAI-compatible endpoint, e.g. {LM_STUDIO_URL}")
    pq.add_argument("--model", default="", help="model id (default gpt-4o, or the loaded local model)")
    pq.add_argument("--tag", default="", help="output suffix; default is the model id")
    pq.set_defaults(fn=cmd_qa)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
