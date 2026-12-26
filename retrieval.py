
import re
import ollama
import chromadb

from bm25_search import search_bm25


# Connect to the existing ChromaDB database
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="quillore_notes"
)


STOP_WORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in",
    "to", "for", "and", "or", "on", "with", "explain",
    "define", "describe", "tell", "me", "about", "how",
    "does", "do", "it", "this", "that", "which", "where",
    "can", "you", "give", "show", "please", "much",
    "what's", "whats"
}


ATTRIBUTE_GROUPS = {
    "price": {
        "price", "prices", "cost", "costs", "priced",
        "rupees", "inr", "rs"
    },
    "motor_rating": {
        "motor", "rating", "rated", "power", "kw", "hp",
        "watt", "watts", "kilowatt"
    },
    "speed": {
        "speed", "velocity", "rpm", "belt"
    },
    "weight": {
        "weight", "mass", "kg", "kilogram"
    },
    "dimensions": {
        "dimension", "dimensions", "length", "width",
        "height", "diameter", "mm", "cm"
    }
}


def query_terms(text):
    """Convert text into searchable terms."""

    words = re.findall(r"\b[\w₹]+\b", text.lower())

    return {
        word for word in words
        if word not in STOP_WORDS
    }


def get_required_attribute(question):
    """Identify the type of value requested by the question."""

    words = query_terms(question)

    if words & ATTRIBUTE_GROUPS["price"]:
        return "price"

    if words & ATTRIBUTE_GROUPS["motor_rating"]:
        return "motor_rating"

    if words & ATTRIBUTE_GROUPS["speed"]:
        return "speed"

    if words & ATTRIBUTE_GROUPS["weight"]:
        return "weight"

    if words & ATTRIBUTE_GROUPS["dimensions"]:
        return "dimensions"

    return None


def attribute_is_present(question, passage):
    """Check whether a passage contains the requested attribute."""

    attribute = get_required_attribute(question)

    if not attribute:
        return True

    passage_words = query_terms(passage)

    return bool(
        passage_words & ATTRIBUTE_GROUPS[attribute]
    )


def search_notes(question, top_k=5):
    """
    Retrieve relevant PDF passages using:
    1. Semantic search
    2. BM25 keyword search
    3. Reciprocal Rank Fusion
    """

    if not question or not question.strip():
        return []

    count = collection.count()

    print("\nDEBUG: Indexed chunks =", count)

    if count == 0:
        return []

    # Search more candidates before selecting the final passages.
    candidate_count = min(max(top_k * 10, 20), count)

    # ---------------------------------------
    # 1. Semantic retrieval
    # ---------------------------------------

    response = ollama.embed(
        model="nomic-embed-text",
        input=question
    )

    semantic = collection.query(
        query_embeddings=[response["embeddings"][0]],
        n_results=candidate_count,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    semantic_results = []

    for i, text in enumerate(semantic["documents"][0]):

        metadata = semantic["metadatas"][0][i] or {}

        semantic_results.append({
            "text": text,
            "source": metadata.get("source", "Unknown PDF"),
            "page": metadata.get("page", "?"),
            "distance": semantic["distances"][0][i],
            "document_id": metadata.get("document_id"),
            "pdf_path": metadata.get("pdf_path")
        })

    # ---------------------------------------
    # 2. BM25 keyword retrieval
    # ---------------------------------------

    stored = collection.get(
        include=["documents", "metadatas"]
    )

    chunks = []

    for text, metadata in zip(
        stored["documents"],
        stored["metadatas"]
    ):

        metadata = metadata or {}

        chunks.append({
            "text": text,
            "source": metadata.get("source", "Unknown PDF"),
            "page": metadata.get("page", "?"),
            "document_id": metadata.get("document_id"),
            "pdf_path": metadata.get("pdf_path")
        })

    keyword_results = search_bm25(
        chunks,
        question,
        top_k=candidate_count
    )

    # ---------------------------------------
    # 3. Reciprocal Rank Fusion
    # ---------------------------------------

    fused = {}

    def add_results(results):

        for rank, item in enumerate(results, start=1):

            key = (
                item.get("document_id"),
                item.get("source", "Unknown PDF"),
                str(item.get("page", "?")),
                item.get("text", "")
            )

            if key not in fused:
                fused[key] = {
                    **item,
                    "rrf_score": 0.0
                }

            fused[key]["rrf_score"] += 1 / (60 + rank)

    add_results(semantic_results)
    add_results(keyword_results)

    # ---------------------------------------
    # 4. Calculate keyword coverage
    # ---------------------------------------

    terms = query_terms(question)

    for item in fused.values():

        passage_words = query_terms(item["text"])

        item["term_coverage"] = (
            len(terms & passage_words) / len(terms)
            if terms else 0.0
        )

    # ---------------------------------------
    # 5. Rank passages
    # ---------------------------------------

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            item["rrf_score"],
            item["term_coverage"]
        ),
        reverse=True
    )

    # ---------------------------------------
    # 6. Filter by requested attribute
    # ---------------------------------------

    filtered = []

    for item in ranked:

        if attribute_is_present(question, item["text"]):
            filtered.append(item)

    # For general questions, avoid passages with
    # almost no overlap with the question.
    if not get_required_attribute(question):

        filtered = [
            item for item in filtered
            if item["term_coverage"] >= 0.15
        ]

    # ---------------------------------------
    # 7. Remove duplicate passages
    # ---------------------------------------

    results = []
    seen = set()

    for item in filtered:

        key = (
            item.get("source"),
            str(item.get("page")),
            item.get("text")
        )

        if key in seen:
            continue

        seen.add(key)
        results.append(item)

        if len(results) >= top_k:
            break

    # ---------------------------------------
    # 8. Debug information
    # ---------------------------------------

    print("\nDEBUG: Retrieved passages =", len(results))

    for i, item in enumerate(results, start=1):

        print(f"\nRESULT {i}")
        print("SOURCE:", item.get("source"))
        print("PAGE:", item.get("page"))
        print("DISTANCE:", item.get("distance"))
        print("COVERAGE:", round(item.get("term_coverage", 0), 2))
        print("PDF PATH:", item.get("pdf_path"))
        print("TEXT:", item.get("text", "")[:500])

    return results


if __name__ == "__main__":

    while True:

        question = input(
            "\nAsk a question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            break

        try:

            results = search_notes(question)

            if not results:
                print("No sufficiently relevant results found.")
                continue

            for i, item in enumerate(results, start=1):

                print(f"\nResult {i}")
                print("Source:", item["source"])
                print("Page:", item["page"])
                print("Coverage:", round(item["term_coverage"], 2))
                print("Text:", item["text"][:500])

        except Exception as error:
            print("Search error:", error)
