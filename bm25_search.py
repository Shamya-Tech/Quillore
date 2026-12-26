
import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    """Convert text into lowercase searchable words."""
    return re.findall(r"\b\w+\b", text.lower())


def search_bm25(chunks, question, top_k=3):
    """
    Search document chunks using BM25 keyword retrieval.

    Preserves all original chunk metadata, including:
    source, page, document_id and pdf_path.
    """

    if not chunks or not question or not question.strip():
        return []

    # Keep valid chunks
    valid_chunks = [
        chunk for chunk in chunks
        if isinstance(chunk.get("text"), str)
        and chunk["text"].strip()
    ]

    if not valid_chunks:
        return []

    # Tokenize document chunks
    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in valid_chunks
    ]

    # Remove chunks with no searchable tokens
    searchable = [
        (chunk, tokens)
        for chunk, tokens in zip(valid_chunks, tokenized_chunks)
        if tokens
    ]

    if not searchable:
        return []

    valid_chunks = [item[0] for item in searchable]
    tokenized_chunks = [item[1] for item in searchable]

    # Build BM25 index
    bm25 = BM25Okapi(tokenized_chunks)

    # Tokenize question
    question_tokens = tokenize(question)

    if not question_tokens:
        return []

    # Calculate BM25 scores
    scores = bm25.get_scores(question_tokens)

    # Rank results
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for i in ranked_indices:

        score = float(scores[i])

        if score <= 0:
            continue

        # Copy every original field instead of
        # creating a new dictionary with limited fields.
        result = dict(valid_chunks[i])

        result["score"] = score

        results.append(result)

        if len(results) >= max(1, top_k):
            break

    return results
