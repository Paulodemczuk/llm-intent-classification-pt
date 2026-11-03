"""Compare zero-shot and few-shot classification on MASSIVE pt-PT."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from statistics import mean, stdev
from time import perf_counter
from urllib.request import Request, urlopen


SCENARIOS = {"alarm", "calendar"}
SPLITS = ("train", "dev", "test")
INVALID = "<invalid>"
SERVER = "http://localhost:11434/api/"
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 32, "num_ctx": 2048}


def prepare(rows, split, limit, seeds):
    rows = sorted(
        (row for row in rows if row["locale"] == "pt-PT"
         and row["scenario"] in SCENARIOS),
        key=lambda row: row["id"],
    )
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("IDs repetidos no recorte.")
    counts = Counter((row["partition"], row["intent"]) for row in rows)
    labels = sorted({row["intent"] for row in rows})
    if not labels or any(not counts[part, label] for part in SPLITS for label in labels):
        raise ValueError("Cada classe precisa aparecer em treino, dev e teste.")

    sampler = random.Random(42)
    targets = []
    for label in labels:
        candidates = [row for row in rows if row["partition"] == split
                      and row["intent"] == label]
        targets.extend(sampler.sample(candidates, min(limit, len(candidates)))
                       if limit else candidates)
    sampler.shuffle(targets)

    # Exclude verbatim duplicates across partitions from the demonstration pool.
    held_out = {row["utt"].strip().casefold() for row in rows
                if row["partition"] in ("dev", "test")}
    pools = {label: [row for row in rows if row["partition"] == "train"
                     and row["intent"] == label
                     and row["utt"].strip().casefold() not in held_out]
             for label in labels}
    if any(not pool for pool in pools.values()):
        raise ValueError("Uma classe ficou sem candidatos únicos de treino.")
    demos = {}
    for seed in seeds:
        sampler = random.Random(seed)
        group = [sampler.choice(pools[label]) for label in labels]
        sampler.shuffle(group)
        demos[seed] = group
    return labels, targets, demos


def prompts(labels, target, demos):
    messages = [{"role": "system", "content": (
        "Classifica a intenção do comando de um assistente virtual. "
        "Responde apenas com um dos seguintes rótulos, sem explicação: "
        + ", ".join(labels)
    )}]
    for row in demos:
        messages.append({"role": "user", "content": row["utt"]})
        messages.append({"role": "assistant", "content": row["intent"]})
    messages.append({"role": "user", "content": target["utt"]})
    return messages


def evaluate(labels, results):
    confusion = {label: dict.fromkeys([*labels, INVALID], 0) for label in labels}
    for row in results:
        predicted = row["response"].strip()
        confusion[row["gold"]][predicted if predicted in labels else INVALID] += 1
    per_class = {}
    for label in labels:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_count = sum(row[label] for row in confusion.values())
        per_class[label] = {
            "support": support,
            "precision": tp / predicted_count if predicted_count else 0,
            "recall": tp / support if support else 0,
            "f1": 2 * tp / (support + predicted_count) if support + predicted_count else 0,
        }
    return {
        "n": len(results),
        "macro_f1": mean(row["f1"] for row in per_class.values()),
        "accuracy": sum(confusion[label][label] for label in labels) / len(results),
        "invalid_rate": sum(row[INVALID] for row in confusion.values()) / len(results),
        "mean_input_tokens": mean(row["input_tokens"] for row in results),
        "mean_elapsed_s": mean(row["elapsed_s"] for row in results),
        "per_class": per_class,
        "confusion": confusion,
    }


def api(route, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(SERVER + route, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(args, raw, labels, targets, demos):
    model = next((item for item in api("tags")["models"] if item["name"] == args.model), None)
    if model is None:
        raise ValueError(f"Modelo ausente. Execute: ollama pull {args.model}")
    version = api("version")["version"]
    conditions = {"zero": [], **{f"few_{seed}": group for seed, group in demos.items()}}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {
        "dataset_sha256": sha256(raw).hexdigest(),
        "split": args.split, "limit_per_class": args.limit_per_class,
        "scenarios": sorted(SCENARIOS), "labels": labels,
        "target_ids": [row["id"] for row in targets],
        "demonstrations": {name: group for name, group in conditions.items()},
        "prompt_examples": {name: prompts(labels, targets[0], group)[:-1]
                            for name, group in conditions.items()},
        "model": model, "options": OPTIONS, "ollama_version": version,
        "platform": platform.platform(), "python": platform.python_version(),
    })
    results = {name: [] for name in conditions}
    # Rotate execution order across targets to reduce systematic warm-cache effects.
    names = list(conditions)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for index, target in enumerate(targets):
            offset = index % len(names)
            for name in names[offset:] + names[:offset]:
                start = perf_counter()
                response = api("chat", {
                    "model": args.model, "stream": False, "options": OPTIONS,
                    "messages": prompts(labels, target, conditions[name]),
                })
                elapsed = perf_counter() - start
                row = {
                    "condition": name, "id": target["id"], "text": target["utt"],
                    "gold": target["intent"], "response": response["message"]["content"],
                    "input_tokens": response["prompt_eval_count"],
                    "output_tokens": response["eval_count"],
                    "elapsed_s": elapsed,
                }
                results[name].append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(targets):
                print(f"{index + 1}/{len(targets)} itens avaliados", flush=True)
    metrics = {name: evaluate(labels, rows) for name, rows in results.items()}
    deltas = [metrics[name]["macro_f1"] - metrics["zero"]["macro_f1"] for name in names[1:]]
    write_json(args.output / "metrics.json", {
        "conditions": metrics, "macro_f1_deltas": dict(zip(names[1:], deltas)),
        "mean_delta": mean(deltas),
        "sample_sd_delta": stdev(deltas) if len(deltas) > 1 else None,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit-per-class", type=int, default=0)
    parser.add_argument("--demo-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit_per_class < 0 or len(set(args.demo_seeds)) != len(args.demo_seeds):
        parser.error("Use limite não negativo e sementes distintas.")
    if not args.inspect and args.output is None:
        parser.error("Informe --output para gravar a execução.")
    try:
        raw = args.dataset.read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
        labels, targets, demos = prepare(rows, args.split, args.limit_per_class, args.demo_seeds)
        if args.inspect:
            counts = Counter((row["intent"], row["partition"]) for row in rows
                             if row["locale"] == "pt-PT" and row["scenario"] in SCENARIOS)
            print("intencao\ttrain\tdev\ttest")
            for label in labels:
                print(label, *(counts[label, part] for part in SPLITS), sep="\t")
            print(f"Itens selecionados ({args.split}): {len(targets)}")
        else:
            run(args, raw, labels, targets, demos)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Erro: {error}\n")


if __name__ == "__main__":
    main()
