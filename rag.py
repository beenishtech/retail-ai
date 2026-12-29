"""Task 2: chunking, embeddings, ChromaDB, retrieval, cited answers, 'not enough info' handling."""
import functools, glob, os, re
import chromadb
from chromadb.config import Settings
import llm

NOT_FOUND = "The company documents do not contain enough information to answer this."
STOP = set("a an the is are was be of to in on for and or can i do does how what which who when my our your "
           "their company policy with within after before it this that from by will would should me we".split())

def words(text):
    return {w[:5].rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2}

def chunks():
    out = []
    for path in sorted(glob.glob("docs/*.txt")):
        name = os.path.basename(path)
        text = open(path, encoding="utf-8").read()
        if name == "Product_Catalog.txt":      # table: keep the warranty terms and each product separate
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            parts = [" ".join(l for l in lines if "warranty" in l)]
            for l in lines:
                m = re.match(r"(\d+)\s+(.+?)\s+(Cooling|Kitchen|Audio|Office)\s+(\d+)$", l)
                if m:
                    # attach the warranty sentence that applies to this product's category
                    terms = [t for t in lines if "warranty" in t and (m[3] in t or ("other" in t and m[3] != "Audio"))]
                    parts.append(f"{m[2]}: category {m[3]}, price PKR {m[4]}. {' '.join(terms)}")
        else:                                   # one chunk per paragraph
            parts = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
        title = name[:-4].replace("_", " ")
        out += [{"id": f"{name}#{i}", "title": title, "text": p} for i, p in enumerate(parts, 1) if p]
    return out

class _TfidfEmbed:
    """Offline fallback if the MiniLM model cannot be downloaded."""
    def __init__(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(analyzer=lambda t: list(words(t))).fit(texts)
    def __call__(self, texts):
        return self.v.transform(texts).toarray().tolist()

@functools.lru_cache
def index():
    data = chunks()
    docs = [f"{c['title']}: {c['text']}" for c in data]
    try:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        embed = DefaultEmbeddingFunction()       # local all-MiniLM-L6-v2, no API quota used
        vectors, backend = embed(docs), "all-MiniLM-L6-v2"
    except Exception:
        embed = _TfidfEmbed(docs)
        vectors, backend = embed(docs), "TF-IDF"
    client = chromadb.PersistentClient(path="vector_db", settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection("policies")
    except Exception:
        pass
    col = client.create_collection("policies", metadata={"hnsw:space": "cosine"}, embedding_function=None)
    col.add(ids=[c["id"] for c in data], documents=docs, embeddings=vectors,
            metadatas=[{"title": c["title"]} for c in data])
    return col, embed, backend

def retrieve(query, k=4):
    col, embed, _ = index()
    r = col.query(query_embeddings=embed([query]), n_results=k)
    return [{"source": i, "text": d, "score": round(1 - dist, 3)}
            for i, d, dist in zip(r["ids"][0], r["documents"][0], r["distances"][0])]

def relevant(query, hits):
    q = words(query)
    backend = index()[2]
    strong = 0.45 if backend != "TF-IDF" else 0.25
    return [h for h in hits if h["score"] >= strong or (q & words(h["text"]) and h["score"] > 0.05)]

def context(hits):
    return "\n".join(f"[{h['source']}] {h['text']}" for h in hits)

def answer(query):
    hits = relevant(query, retrieve(query, 5))
    if not hits:
        return NOT_FOUND
    text, model = llm.ask(
        "Answer using ONLY the context. Cite sources in square brackets after each claim, e.g. "
        f"[Return_Policy.txt#1]. State any conditions. If the context is not enough, reply exactly: {NOT_FOUND}\n\n"
        f"Context:\n{context(hits)}\n\nQuestion: {query}")
    if text:
        return text
    return "Relevant policy text (no LLM available, check that it answers your question):\n" + \
           "\n".join(f"- {h['text']} [{h['source']}]" for h in hits[:4])
