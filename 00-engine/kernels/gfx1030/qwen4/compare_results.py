"""Compare two completed driver runs. Usage: python3 compare_results.py BASELINE.json HYBRID.json."""
import argparse
import json
import math
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_run(path):
    with open(path) as stream:
        run = json.load(stream)
    require(isinstance(run["prompt"], str) and run["prompt"], "missing prompt")
    ids = run["generated_ids"]
    prompt = run["prompt_ids"]
    require(isinstance(ids, list) and len(ids) == 24, "expected 24 generated tokens")
    require(isinstance(prompt, list) and 0 < len(prompt) <= 104, "invalid prompt length")
    require(type(run["decode_evaluations"]) is int and run["decode_evaluations"] == 23,
            "expected 23 decode evaluations")
    for field in ("prefill_seconds", "decode_seconds"):
        require(numeric(run[field]) and run[field] > 0, f"invalid {field}")
    size = len(run["first_logits"])
    require(all(type(i) is int and 0 <= i < size for i in ids + prompt), "invalid token ID")
    for field, expected in (("first_logits", ids[0]), ("final_logits", ids[-1])):
        row = run[field]
        require(isinstance(row, list) and len(row) == size and all(map(numeric, row)),
                f"invalid {field}")
        # max_element in the C++ driver chooses the lowest ID on an exact tie.
        require(row.index(max(row)) == expected, f"{field} disagrees with recorded token")
    return run


def compare(base, hybrid):
    require(base["prompt"] == hybrid["prompt"] and base["prompt_ids"] == hybrid["prompt_ids"],
            "prompts or prompt IDs differ")
    require(len(base["first_logits"]) == len(hybrid["first_logits"]), "vocabulary sizes differ")
    pairs = list(zip(base["generated_ids"], hybrid["generated_ids"]))
    differences = [i + 1 for i, (a, b) in enumerate(pairs) if a != b]
    print(f"Matching generated IDs: {24 - len(differences)}/24")
    if differences:
        first = differences[0]
        print(f"First difference at token {first}: baseline {pairs[first-1][0]}, hybrid {pairs[first-1][1]}")
    for field in ("first_logits", "final_logits"):
        if field == "final_logits" and any(i < 24 for i in differences):
            print("Final logits have different token histories. Numerical comparison skipped.")
            continue
        a, b = base[field], hybrid[field]
        errors = [abs(x-y) for x, y in zip(a, b)]
        rms = math.sqrt(math.fsum(x*x for x in errors) / len(errors))
        worst = errors.index(max(errors))
        print(f"{field}: max absolute error {errors[worst]:.8g} at ID {worst}, RMS error {rms:.8g}")
    for phase, count in (("prefill", len(base["prompt_ids"])), ("decode", 23)):
        a, b = (count / run[phase + "_seconds"] for run in (base, hybrid))
        print(f"{phase}: baseline {a:.4f}, hybrid {b:.4f} tokens/s, hybrid/baseline {b/a:.4f}x")
    return 1 if differences else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("hybrid")
    args = parser.parse_args()
    try:
        sys.exit(compare(read_run(args.baseline), read_run(args.hybrid)))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        print(f"Invalid comparison input: {error}", file=sys.stderr)
        sys.exit(2)
