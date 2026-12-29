"""Run: python -m unittest -v   (no API key needed, no quota used)"""
import os, unittest
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("GROQ_API_KEY", None)
import analysis, llm, rag
llm.providers = lambda: []          # never call an LLM in tests, even if .env has a key

class ProjectTests(unittest.TestCase):
    def test_cleaning_and_revenue(self):
        orders, reviews, log = analysis.load()
        self.assertEqual(log["duplicates_removed"], 15)
        self.assertEqual(round(orders[orders.status == "Completed"].net_revenue.sum()), 96508360)
        self.assertEqual(len(reviews), 1200)

    def test_classification_examples(self):
        import pandas as pd
        for row in pd.read_csv("data/examples.csv").itertuples():
            self.assertEqual(analysis.classify(row.review_text), row.label, row.review_text)

    def test_unsupported_question(self):
        self.assertEqual(rag.answer("Do you offer international shipping to Dubai?"), rag.NOT_FOUND)

if __name__ == "__main__":
    unittest.main()
