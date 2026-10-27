import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from triage.data import ROOT, clean_reviews, load_corpus
from triage.llm import LLMClient, LLMError, PROMPT, PROVIDERS
from triage.model import (
    MIN_TEST_PRECISION, MIN_TEST_RECALL, SEED, fit_model, majority_predictions,
    score_reviews, split_corpus,
)

DEFAULT_REPORT = ROOT / "reports" / "benchmark.json"


def summarize(actual: np.ndarray, predictions: np.ndarray) -> dict:
    flagged = predictions == 0
    negative = actual == 0
    true_positives = int((flagged & negative).sum())
    return {
        "macro_f1": float(f1_score(actual, predictions, average="macro", labels=[0, 1], zero_division=0)),
        "negative_precision": true_positives / max(int(flagged.sum()), 1),
        "negative_recall": true_positives / max(int(negative.sum()), 1),
        "coverage": float(np.mean(np.isin(predictions, [0, 1]))),
        "accuracy": float(np.mean(predictions == actual)),
        "flagged": int(flagged.sum()),
        "false_negatives": int((negative & ~flagged).sum()),
        "false_positives": int((~negative & flagged).sum()),
        "n": len(actual),
    }


def paired_comparison(actual: np.ndarray, local: np.ndarray, baseline: np.ndarray) -> dict:
    local_hits = local == actual
    baseline_hits = baseline == actual
    only_local = int((local_hits & ~baseline_hits).sum())
    only_baseline = int((baseline_hits & ~local_hits).sum())
    differences = local_hits.astype(int) - baseline_hits.astype(int)
    rng = np.random.default_rng(SEED)
    samples = rng.choice(differences, size=(2000, len(actual)), replace=True).mean(axis=1)
    disagreements = only_local + only_baseline
    return {
        "accuracy_delta": float(differences.mean()),
        "bootstrap_95_ci": np.quantile(samples, [0.025, 0.975]).tolist(),
        "only_local_correct": only_local,
        "only_baseline_correct": only_baseline,
        "mcnemar_exact_p": float(binomtest(only_local, disagreements).pvalue) if disagreements else 1.0,
    }


def offline_report(train, validation, test, threshold: float, audit: dict) -> dict:
    actual = test["label"].to_numpy()
    local = test["prediction"].to_numpy()
    majority = majority_predictions(train, test)
    local_metrics = summarize(actual, local)
    return {
        "dataset": "UCI Sentiment Labelled Sentences",
        "seed": SEED,
        "cleaning": audit,
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "negative_threshold": threshold,
        "targets": {"negative_recall": MIN_TEST_RECALL, "negative_precision": MIN_TEST_PRECISION},
        "targets_met": local_metrics["negative_recall"] >= MIN_TEST_RECALL
        and local_metrics["negative_precision"] >= MIN_TEST_PRECISION,
        "models": {"majority": summarize(actual, majority), "tfidf_logreg": local_metrics},
        "by_source": {
            source: summarize(group["label"].to_numpy(), group["prediction"].to_numpy())
            for source, group in test.groupby("source")
        },
        "paired_accuracy": paired_comparison(actual, local, majority),
        "false_negative_examples": (
            test.loc[(test["label"] == 0) & (test["prediction"] == 1), ["source", "text", "negative_score"]]
            .nsmallest(5, "negative_score").to_dict("records")
        ),
    }


def evaluation_cohort(test, per_stratum: int):
    groups = test.groupby(["source", "label"], sort=True)
    cohort = test if per_stratum == 0 else groups.sample(n=min(per_stratum, groups.size().min()), random_state=SEED)
    return cohort.sort_values("review_id")


def cohort_metrics(train, cohort, predictions) -> dict:
    actual = cohort["label"].to_numpy()
    return {
        "llm": summarize(actual, np.asarray(predictions)),
        "tfidf_logreg": summarize(actual, cohort["prediction"].to_numpy()),
        "majority": summarize(actual, majority_predictions(train, cohort)),
    }


def manual_prompt(cohort) -> dict:
    return {
        "instruction": (
            PROMPT.split("Return one JSON object only:")[0]
            + 'Return a JSON array only, with one object {"id":1,"sentiment":"positive"} per review. '
            "Keep the id of each review. Use positive and negative as the only labels."
        ),
        "reviews": [{"id": i, "text": text} for i, text in enumerate(cohort["text"], start=1)],
    }


def read_manual_labels(path: Path, size: int) -> list[int]:
    labels = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(labels, list):
        raise ValueError("Ожидался JSON-массив.")
    mapped = {}
    for row in labels:
        if not isinstance(row, dict) or type(row.get("id")) is not int:
            raise ValueError("Каждой записи нужен числовой id.")
        review_id = row["id"]
        if review_id in mapped or row.get("sentiment") not in ("positive", "negative"):
            raise ValueError("Повтор id или недопустимая метка.")
        mapped[review_id] = int(row["sentiment"] == "positive")
    if set(mapped) != set(range(1, size + 1)):
        raise ValueError("Список id должен совпадать с выгруженной выборкой.")
    return [mapped[i] for i in range(1, size + 1)]


def benchmark_llm(train, cohort, client: LLMClient, per_stratum: int) -> dict:
    predictions, latencies = [], []
    errors = Counter()
    for row in cohort.itertuples():
        started = perf_counter()
        try:
            predictions.append(client.classify(row.text))
        except LLMError as error:
            predictions.append(-1)
            errors[str(error)] += 1
            if str(error).endswith(("HTTP 401", "HTTP 403", "HTTP 404")):
                raise
        latencies.append(perf_counter() - started)
        sleep(0.2)

    return {
        "provider": client.provider,
        "model": client.model,
        "requested_per_stratum": per_stratum,
        "cohort_ids": cohort["review_id"].tolist(),
        "models": cohort_metrics(train, cohort, predictions),
        "errors": dict(errors),
        "latency_seconds": {"p50": float(np.median(latencies)), "p95": float(np.quantile(latencies, 0.95))},
    }


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Воспроизводимая оценка Review Triage")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--provider", choices=PROVIDERS)
    modes.add_argument("--export-prompt", action="store_true", help="Экспорт промпта без меток для чата")
    modes.add_argument("--manual-labels", type=Path, help="JSON с ответом чата на выгруженный промпт")
    parser.add_argument("--model", help="ID модели в аккаунте выбранного провайдера")
    parser.add_argument("--per-stratum", type=int, default=5, help="Записей на пару источник–класс (0 — весь тест)")
    parser.add_argument("--output", type=Path, help="Путь для JSON-отчёта")
    args = parser.parse_args()
    if bool(args.provider or args.manual_labels) != bool(args.model) or args.per_stratum < 0:
        parser.error("Для API и импорта укажите --model. Значение --per-stratum должно быть ≥ 0.")
    try:
        client = LLMClient(args.provider, args.model) if args.provider else None
        corpus, audit = clean_reviews(load_corpus(), labelled=True)
        train, validation, test = split_corpus(corpus)
        model, threshold = fit_model(train, validation)
        scored = score_reviews(test, model, threshold)
        cohort = evaluation_cohort(scored, args.per_stratum)
        if client:
            report = benchmark_llm(train, cohort, client, args.per_stratum)
            output = args.output or ROOT / "reports" / "llm" / f"{client.provider}.json"
        elif args.export_prompt:
            report = manual_prompt(cohort)
            output = args.output or ROOT / "reports" / "llm" / "manual-prompt.json"
        elif args.manual_labels:
            predictions = read_manual_labels(args.manual_labels, len(cohort))
            report = {
                "mode": "manual_chat",
                "model": args.model,
                "requested_per_stratum": args.per_stratum,
                "cohort_ids": cohort["review_id"].tolist(),
                "models": cohort_metrics(train, cohort, predictions),
            }
            output = args.output or ROOT / "reports" / "llm" / "manual-result.json"
        else:
            report = offline_report(train, validation, scored, threshold, audit)
            output = args.output or DEFAULT_REPORT
    except (LLMError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Report: {output}")
    for name, metrics in report.get("models", {}).items():
        print(f"{name}: macro-F1={metrics['macro_f1']:.3f}, "
              f"negative recall={metrics['negative_recall']:.3f}, "
              f"negative precision={metrics['negative_precision']:.3f}, n={metrics['n']}")


if __name__ == "__main__":
    main()
