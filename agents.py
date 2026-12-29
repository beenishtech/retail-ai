"""Task 3: Manager + Data Analyst, Classification, Knowledge and Recommendation agents."""
import re, sys
import analysis, llm, rag

class DataAnalystAgent:
    name = "Data Analyst"
    def __init__(self, m): self.m = m
    def run(self, q):
        m, p, mo = self.m, self.m["product"], self.m["monthly"]
        money = lambda x: x.round().astype(int).to_string()
        full = bool(re.search(r"summary|overall|performance", q))
        asked = lambda pattern: full or re.search(pattern, q)
        out = []
        if asked(r"total|revenue|sales$") and not re.search(r"product|cit|month|categor|channel|online", q) or full:
            out.append(f"Total net revenue: PKR {p.net.sum():,.0f} (before discount {p.gross.sum():,.0f}; "
                       f"Completed orders only).")
        if asked(r"product|top|best"):
            out.append(f"Highest revenue product: {p.index[0]} (PKR {p.net.iloc[0]:,.0f}).\n"
                       f"Top 5 by revenue:\n{money(p.net.head(5))}")
        if asked(r"month|trend"):
            out.append(f"Monthly net revenue (PKR):\n{money(mo.net_revenue)}\n"
                       f"Best month: {mo.net_revenue.idxmax()}, weakest: {mo.net_revenue.idxmin()}.")
        if asked(r"cit(y|ies)"):
            out.append(f"Highest sales city: {m['city'].index[0]}.\nNet revenue by city (PKR):\n{money(m['city'])}")
        if asked(r"online|store|channel"):
            out.append(f"Online vs Store (Completed):\n{m['channel'].round().astype(int).to_string()}")
        if asked(r"cancel|returned|return rate|status"):
            out.append(f"Orders by status (value in PKR):\n{m['status'].round().astype(int).to_string()}")
        if re.search(r"categor", q):
            out.append(f"Net revenue by category (PKR):\n{money(m['category'])}")
        return "\n\n".join(out) or f"Total net revenue: PKR {p.net.sum():,.0f}.\nTop 5:\n{money(p.net.head(5))}"

class ClassificationAgent:
    name = "Classification"
    def __init__(self, m, reviews): self.m, self.r = m, reviews
    def run(self, q):
        if re.search(r"classify\s*[:\"']", q):
            text = re.split(r"classify\s*:?", q, maxsplit=1)[1].strip(" \"'")
            label = analysis.classify(text)
            if label == "Unclassified":
                reply, _ = llm.ask(f"Classify into one of {analysis.CATEGORIES}. Reply with the label only: {text}")
                label = reply or label
            return f"'{text}' -> {label}"
        p = self.m["product"].sort_values(["defects", "defect_rate_pct"], ascending=False)
        rate = p.defect_rate_pct.idxmax()
        common = self.r[self.r.category != "Positive Feedback"].review_text.value_counts().head(6)
        issues = self.m["reviews"].drop("Positive Feedback", errors="ignore")
        return (f"Most common complaint category: {issues.idxmax()} ({issues.max()} reviews).\n"
                f"Most defect complaints: {p.index[0]} ({p.defects.iloc[0]}).\n"
                f"Highest defect complaint rate: {rate} ({p.defect_rate_pct[rate]}% of delivered orders).\n\n"
                f"Reviews by category:\n{self.m['reviews'].to_string()}\n\n"
                f"Defects by product:\n{p[['defects', 'defect_rate_pct', 'complaints']].head(6).to_string()}\n\n"
                f"Most frequent complaints:\n{common.to_string()}\n\n"
                f"Feedback by product category:\n{self.m['feedback_by_category'].to_string()}")

class KnowledgeAgent:
    name = "Knowledge (RAG)"
    def run(self, q): return rag.answer(q)

class RecommendationAgent:
    name = "Recommendation"
    def __init__(self, m, reviews): self.m, self.r = m, reviews
    def run(self, q, findings):
        p = self.m["product"].copy()
        # priority = defect rate, return rate and revenue at stake, each scaled 0-1
        p["priority"] = (0.5 * p.defect_rate_pct / p.defect_rate_pct.max()
                         + 0.2 * p.return_rate_pct / p.return_rate_pct.max() + 0.3 * p.net / p.net.max())
        first = p.sort_values("priority", ascending=False).head(3)
        queries = ["defective product replacement repair warranty", "delayed order courier escalation",
                   "duplicate charges refund", "missing or incorrect products report"]
        hits = {h["source"]: h for s in queries for h in rag.retrieve(s, 2)}.values()
        table = first[["defects", "defect_rate_pct", "return_rate_pct", "net"]].round(2).to_string()
        text, _ = llm.ask(
            "You advise retail management in Pakistan. Using only these findings and policies, give up to 5 short "
            "prioritised recommendations. Cite policies like [Warranty_Policy.txt#1]. Do not invent numbers. "
            "Say which ideas are suggestions rather than existing policy.\n\n"
            f"Question: {q}\n\nInvestigate first:\n{table}\n\nFindings:\n{findings}\n\nPolicies:\n{rag.context(hits)}")
        if text:
            return f"Investigate first:\n{table}\n\n{text}"
        # no LLM: build each action from the complaint data and the best matching policy chunk
        lines = [f"Investigate first (score: 50% defect rate, 20% return rate, 30% revenue):\n{table}", "",
                 "Actions by complaint category (most frequent first):"]
        issues = self.r[self.r.category.isin([c for c in analysis.CATEGORIES if c != "Positive Feedback"])]
        for n, (cat, count) in enumerate(issues.category.value_counts().items(), 1):
            rows = issues[issues.category == cat]
            texts = rows.review_text.value_counts().head(2).index
            doc = "Warranty" if cat == "Product Defect" else cat.split()[0]     # policy file for this class
            policy = " ".join(f"{c['text']} [{c['id']}]" for c in rag.chunks() if c["id"].startswith(doc))
            lines.append(f"{n}. {cat}: {count} complaints, mostly for {rows.product_name.value_counts().index[0]}. "
                         f"Common issues: {' / '.join(texts)}\n   Apply policy: {policy}")
        return "\n".join(lines)

class ManagerAgent:
    def __init__(self):
        _, m = analysis.run()
        _, reviews, _ = analysis.load()
        self.data, self.cls = DataAnalystAgent(m), ClassificationAgent(m, reviews)
        self.know, self.rec = KnowledgeAgent(), RecommendationAgent(m, reviews)
        self.m = m

    def route(self, q):
        """Keyword routing costs no API calls; the LLM is asked only when keywords find nothing."""
        tags = []
        if re.search(r"summary|overall|performance", q):
            tags = ["data", "classification", "recommendation"]
        elif re.search(r"recommend|investigat|improve|should (we|management)|priorit|suggest|action", q):
            tags = ["data", "classification", "recommendation"]
        elif re.search(r"online|channel|in-?store|cancelled|returned|return rate|total revenue", q):
            tags = ["data"]
        elif re.search(r"classify|complain|defect complaint|complaint|review", q):
            tags = ["classification"]
        elif re.search(r"polic|refund|return|warranty|replace|repair|deliver|courier|charge|exchange|cancel|price", q):
            tags = ["knowledge"]
        elif re.search(r"revenue|sales|sold|units|month|trend|top|best|cit(y|ies)|categor", q):
            tags = ["data"]
        if tags:
            return tags
        reply, _ = llm.ask("Pick one word for this query: data (sales numbers), classification (reviews), "
                           f"knowledge (company policy or other). Query: {q}")
        return [next((t for t in ("data", "classification") if reply and t in reply.lower()), "knowledge")]

    def handle(self, query):
        q = query.lower().strip()
        tags = self.route(q)
        steps, findings = [], []
        for tag in tags:
            if tag == "recommendation":
                steps.append((self.rec.name, self.rec.run(query, "\n\n".join(findings))))
            else:
                agent = {"data": self.data, "classification": self.cls, "knowledge": self.know}[tag]
                out = agent.run(query if tag == "knowledge" else q)
                findings.append(out)
                steps.append((agent.name, out))
        if len(steps) > 1:                      # Manager combines the agents' findings
            p, issues = self.m["product"], self.m["reviews"].drop("Positive Feedback", errors="ignore")
            steps.append(("Manager (combined answer)",
                f"Net revenue PKR {p.net.sum():,.0f}, led by {p.index[0]}. Biggest complaint area: "
                f"{issues.idxmax()} ({issues.max()} reviews). Highest defect rate: {p.defect_rate_pct.idxmax()} "
                f"({p.defect_rate_pct.max()}%). See the recommendations above for actions."))
        return steps

EXAMPLES = [
    "What is the total revenue of the company?",
    "Which product generated the highest revenue?",
    "Which city has the highest sales?",
    "Which product has the highest defect complaint rate?",
    "What is the company's return policy?",
    "What is the warranty period for earbuds?",
    "Can a customer return an opened product?",
    "Can a customer replace defective earbuds after five days?",
    "Which products should management investigate first?",
    "Analyze customer complaints and recommend improvements.",
    "Generate an overall business performance summary.",
    "Compare online and store sales.",
    "Do you offer international shipping to Dubai?",
]

def show(manager, q):
    steps = manager.handle(q)
    print(f"\n{'=' * 70}\nQ: {q}\nManager -> {', '.join(n for n, _ in steps)}")
    for name, out in steps:
        print(f"\n--- {name} ---\n{out}")

if __name__ == "__main__":
    mgr = ManagerAgent()
    if "--demo" in sys.argv:
        for q in EXAMPLES:
            show(mgr, q)
    else:
        print("Ask a question (type exit to quit)")
        while (q := input("\n> ").strip()).lower() not in ("exit", "quit"):
            if q:
                show(mgr, q)
