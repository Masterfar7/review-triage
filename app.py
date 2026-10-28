import io
import json

import pandas as pd
import streamlit as st

from triage.analytics import review_queue
from triage.data import ROOT, SOURCE_NAMES, clean_reviews, load_corpus, normalize
from triage.evaluate import DEFAULT_REPORT, offline_report
from triage.llm import LLMClient, LLMError
from triage.model import fit_model, score_reviews, split_corpus

DEMO = ROOT / "data" / "demo.csv"
LABELS = {0: "Негативный", 1: "Позитивный"}
METRIC_LABELS = {
    "macro_f1": "Macro-F1",
    "negative_recall": "Полнота негатива",
    "negative_precision": "Точность очереди",
}

st.set_page_config(page_title="Review Triage", page_icon="💬", layout="wide")


@st.cache_resource
def load_model():
    corpus, audit = clean_reviews(load_corpus(), labelled=True)
    train, validation, test = split_corpus(corpus)
    model, threshold = fit_model(train, validation)
    report = offline_report(train, validation, score_reviews(test, model, threshold), threshold, audit)
    return model, threshold, report


def read_batch(contents: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(contents), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if len(frame) > 20_000:
        raise ValueError("Загрузите до 20 000 строк за один раз.")
    return frame


def export_queue(queue: pd.DataFrame) -> bytes:
    safe = queue.copy()
    for column in ["channel", "text"]:
        begins_with_formula = safe[column].str.match(r"^\s*[=+@\-\t\r\n]")
        safe.loc[begins_with_formula, column] = "'" + safe.loc[begins_with_formula, column]
    return safe.to_csv(index=False).encode("utf-8-sig")


def batch_tab(model, threshold):
    source = st.radio("Источник данных", ["Демо", "CSV"], horizontal=True)
    raw_bytes = DEMO.read_bytes()
    if source == "CSV":
        uploaded = st.file_uploader("CSV в UTF-8 со столбцами source и text", type=["csv"])
        st.download_button("Скачать пример CSV", raw_bytes, "demo.csv", "text/csv")
        if uploaded is None:
            return
        raw_bytes = uploaded.getvalue()

    try:
        reviews, audit = clean_reviews(read_batch(raw_bytes), labelled=False)
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"Не удалось прочитать CSV. {error}")
        return

    if reviews.empty:
        st.info("В файле нет отзывов с текстом.")
        return

    queue = review_queue(score_reviews(reviews, model, threshold))
    left, middle, right = st.columns(3)
    left.metric("В файле", audit["input"], border=True)
    middle.metric("После очистки", audit["output"], border=True)
    right.metric("На проверку", len(queue), border=True)
    st.caption(f"Очистка убрала {audit['empty_text']} пустых строк и {audit['duplicate']} дублей внутри каналов.")

    st.subheader("Очередь на проверку")
    if queue.empty:
        st.success("По текущему порогу в очереди нет отзывов.")
        return
    channels = st.multiselect("Фильтр по каналам", sorted(queue["channel"].unique()))
    shown = queue[queue["channel"].isin(channels)] if channels else queue
    st.dataframe(
        shown, hide_index=True, width="stretch",
        column_config={
            "channel": "Канал",
            "channel_rank": st.column_config.NumberColumn("Место в канале", format="%d"),
            "text": st.column_config.TextColumn("Отзыв", width="large"),
            "negative_score": st.column_config.NumberColumn("Оценка негатива", format="%.3f"),
        },
    )
    st.download_button("Выгрузить очередь", export_queue(shown), "review_queue.csv", "text/csv")


def quality_tab(report):
    metrics = report["models"]["tfidf_logreg"]
    columns = st.columns(3)
    displayed_metrics = {
        "macro_f1": f"{metrics['macro_f1']:.3f}",
        "negative_recall": f"{metrics['negative_recall']:.1%}",
        "negative_precision": f"{metrics['negative_precision']:.2%}",
    }
    for column, (key, label) in zip(columns, METRIC_LABELS.items(), strict=True):
        column.metric(label, displayed_metrics[key].replace(".", ","), border=True)
    st.caption(f"Отложенный тест · {metrics['n']} отзывов · порог негатива {report['negative_threshold']:.3f}")
    if report["targets_met"]:
        st.success("Порог MVP достигнут · полнота ≥ 80%, точность очереди ≥ 70%.")
    else:
        st.warning("Порог MVP не достигнут · цели: полнота ≥ 80%, точность очереди ≥ 70%.")
    st.write(
        f"В очередь попали {metrics['flagged']} отзывов. Из них {metrics['false_positives']} "
        f"оказались позитивными. Модель пропустила {metrics['false_negatives']} негативных отзывов."
    )
    st.subheader("Качество по источникам")
    channels = pd.DataFrame.from_dict(report["by_source"], orient="index")
    channels.index = channels.index.map(SOURCE_NAMES)
    st.bar_chart(
        channels[["negative_recall", "negative_precision"]].rename(columns=METRIC_LABELS),
        color=["#16685E", "#8AB9AE"], height=250, stack=False,
    )

    with st.expander("Сравнение с базовой моделью и примеры пропусков"):
        models = pd.DataFrame.from_dict(report["models"], orient="index")
        models.index = ["Частый класс", "TF-IDF + логистическая регрессия"]
        st.dataframe(models[list(METRIC_LABELS)].rename(columns=METRIC_LABELS).round(3), width="stretch")
        missed = pd.DataFrame(report["false_negative_examples"])
        if not missed.empty:
            missed["source"] = missed["source"].map(SOURCE_NAMES)
            st.dataframe(missed.rename(columns={
                "source": "Канал", "text": "Пропущенный негативный отзыв",
                "negative_score": "Оценка негатива",
            }).round(3), width="stretch", hide_index=True)
    st.download_button("Скачать отчёт JSON", json.dumps(report, ensure_ascii=False, indent=2),
                       DEFAULT_REPORT.name, "application/json")


def single_tab(model, threshold):
    st.caption("Локальная модель работает без ключа. При выборе OpenAI или Kimi текст отправляется провайдеру.")
    with st.form("single_review"):
        text = st.text_area("Англоязычный отзыв", max_chars=2000, placeholder="It stopped charging after two days.")
        provider = st.selectbox("Модель", ["Локальная", "OpenAI", "Kimi"])
        model_id = st.text_input("ID модели OpenAI или Kimi", placeholder="Заполните для внешнего API")
        submitted = st.form_submit_button("Определить тональность", type="primary")
    if not submitted:
        return
    text = normalize(text)
    if not text:
        st.warning("Введите текст отзыва.")
        return
    if provider == "Локальная":
        row = score_reviews(pd.DataFrame({"text": [text]}), model, threshold).iloc[0]
        st.metric("Тональность", LABELS[row["prediction"]])
        st.caption(f"Оценка негатива {row['negative_score']:.3f} · порог {threshold:.3f}")
        return
    try:
        with st.spinner("Запрашиваем модель…"):
            result = LLMClient(provider.lower(), model_id.strip()).classify(text)
        st.metric("Тональность", LABELS[result])
    except LLMError as error:
        st.error(str(error))


def main():
    st.title("Review Triage")
    st.markdown("Очередь негативных отзывов для команды клиентского опыта.")
    st.caption("Английский язык · автоматическая сортировка · решение за оператором")
    model, threshold, report = load_model()
    queue, quality, single = st.tabs(["Очередь отзывов", "Качество модели", "Проверить отзыв"])
    with queue:
        batch_tab(model, threshold)
    with quality:
        quality_tab(report)
    with single:
        single_tab(model, threshold)


if __name__ == "__main__":
    main()
