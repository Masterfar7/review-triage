from contextlib import closing
import sqlite3

import pandas as pd

from triage.data import ROOT, SOURCE_NAMES

FIND_QUEUE = (ROOT / "sql" / "queue.sql").read_text(encoding="utf-8")


def review_queue(scored: pd.DataFrame) -> pd.DataFrame:
    sources = pd.DataFrame({"source": scored["source"].unique()})
    sources["channel"] = sources["source"].map(SOURCE_NAMES).fillna(sources["source"])
    reviews = scored[["review_id", "source", "text"]]
    predictions = scored[["review_id", "prediction", "negative_score"]]
    with closing(sqlite3.connect(":memory:")) as db:
        sources.to_sql("sources", db, index=False)
        reviews.to_sql("reviews", db, index=False)
        predictions.to_sql("predictions", db, index=False)
        return pd.read_sql_query(FIND_QUEUE, db)
