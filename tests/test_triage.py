import io
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from triage.analytics import review_queue
from triage.data import ROOT, clean_reviews, load_corpus
from triage.evaluate import evaluation_cohort, manual_prompt, summarize
from triage.llm import LLMClient, LLMError
from triage.model import fit_model, score_reviews, split_corpus


class DataTests(unittest.TestCase):
    def test_cleaning_and_audit(self):
        raw = pd.DataFrame([
            (" Amazon ", "  Bad  product! ", "0"),
            ("yelp", "BAD product!", "0"),
            ("imdb", "", "1"),
            ("imdb", "unknown label", "2"),
            ("imdb", "same review", "0"),
            ("yelp", "same review", "1"),
            ("imdb", "Loved it!", "1"),
        ], columns=["source", "text", "label"])
        reviews, audit = clean_reviews(raw, labelled=True)
        self.assertEqual(reviews["text"].tolist(), ["Bad product!", "Loved it!"])
        self.assertEqual(audit, dict(input=7, empty_text=1, invalid_label=1, conflict=2, duplicate=1, output=2))

    def test_holdout_and_blind_export(self):
        reviews, audit = clean_reviews(load_corpus(), labelled=True)
        self.assertEqual(audit["input"], 3000)
        self.assertEqual(audit["invalid_label"], 0)
        train, validation, test = split_corpus(reviews)
        keys = [set(part["text"].str.casefold()) for part in (train, validation, test)]
        self.assertEqual(sum(map(len, keys)), len(set.union(*keys)))
        model, threshold = fit_model(train, validation)
        scored = score_reviews(test, model, threshold)
        cohort = evaluation_cohort(scored, 5)
        self.assertEqual(len(cohort), 30)
        self.assertEqual(set(manual_prompt(cohort)["reviews"][0]), {"id", "text"})


class AnalyticsTests(unittest.TestCase):
    def test_queue_only_ranks_negative_reviews_by_channel(self):
        scores = pd.DataFrame([
            ("b", "imdb", "Second", 0, 0.7),
            ("a", "imdb", "First", 0, 0.7),
            ("c", "yelp", "Other channel", 0, 0.8),
            ("d", "yelp", "Excluded", 1, 0.3),
        ], columns=["review_id", "source", "text", "prediction", "negative_score"])
        queue = review_queue(scores)
        self.assertEqual(queue["text"].tolist(), ["Other channel", "First", "Second"])
        self.assertEqual(queue["channel_rank"].tolist(), [1, 1, 2])

    def test_missing_llm_prediction_is_a_miss(self):
        metrics = summarize(np.asarray([0, 0, 1]), np.asarray([-1, 0, 1]))
        self.assertEqual(metrics["coverage"], 2 / 3)
        self.assertEqual(metrics["negative_recall"], 0.5)
        self.assertEqual(metrics["false_negatives"], 1)


class LLMTests(unittest.TestCase):
    @patch.dict("os.environ", {"MOONSHOT_API_KEY": "mock-token"})
    @patch("triage.llm.urlopen")
    def test_kimi_request_and_strict_json(self, urlopen):
        client = LLMClient("kimi", "test-model")
        completion = {"choices": [{"finish_reason": "stop", "message": {"content": '{"sentiment":"negative"}'}}]}
        urlopen.return_value = io.BytesIO(json.dumps(completion).encode())
        self.assertEqual(client.classify("It broke."), 0)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.moonshot.ai/v1/chat/completions")
        self.assertEqual(json.loads(request.data)["model"], "test-model")
        completion["choices"][0]["message"]["content"] = '{"sentiment":"unexpected"}'
        urlopen.return_value = io.BytesIO(json.dumps(completion).encode())
        with self.assertRaises(LLMError):
            client.classify("It broke.")

    @patch.dict("os.environ", {"OPENAI_API_KEY": ""})
    def test_missing_key_is_explained(self):
        with self.assertRaisesRegex(LLMError, "OPENAI_API_KEY"):
            LLMClient("openai", "test-model")


class StreamlitTests(unittest.TestCase):
    def test_demo_queue_filters_and_single_review(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "9")
        app.multiselect[0].set_value(["Yelp"]).run()
        queue = app.dataframe[0].value
        self.assertTrue(len(queue) > 0)
        self.assertEqual(set(queue["channel"]), {"Yelp"})
        app.text_area[0].set_value("It stopped working. Terrible quality.")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[-1].value, "Негативный")
        app.radio[0].set_value("CSV").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("file_uploader")), 1)


if __name__ == "__main__":
    unittest.main()
