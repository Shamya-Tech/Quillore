
import re
import ollama

from retrieval import search_notes, collection


MODEL = "llama3.2:1b"

INSUFFICIENT = (
    "I couldn't find enough information in your uploaded "
    "documents to answer this question."
)


def answer_question(question):

    question = question.strip()

    if not question:
        return {
            "answer": INSUFFICIENT,
            "citations": []
        }

    if collection.count() == 0:
        return {
            "answer": "Please upload a PDF before asking a question.",
            "citations": []
        }

    # ---------------------------------------
    # 1. Retrieve relevant passages
    # ---------------------------------------

    try:
        passages = search_notes(
            question,
            top_k=5
        )

    except Exception as error:
        return {
            "answer": f"Search failed: {error}",
            "citations": []
        }

    if not passages:
        return {
            "answer": INSUFFICIENT,
            "citations": []
        }

    # ---------------------------------------
    # 2. Prepare context
    # ---------------------------------------

    context = "\n\n".join(
        f"[{i}]\n{passage.get('text', '')}"
        for i, passage in enumerate(passages, start=1)
    )

    # ---------------------------------------
    # 3. Prepare concise answer prompt
    # ---------------------------------------

    
    prompt = f"""
You are Quillore, an intelligent research assistant
that answers questions using uploaded PDF documents.

Your goal is to explain information clearly and accurately,
like a knowledgeable tutor who understands the question.

STRICT RULES:

1. Answer the exact question asked.
2. Use ONLY information supported by the retrieved passages.
3. Never use outside knowledge or make assumptions.
4. Give a clear, natural answer in complete sentences.
5. Be concise, but do not make answers so short that
   they become incomplete or unclear.
6. For simple factual questions, use 1-2 sentences.
7. For questions asking "what is" or "what does it mean",
   explain the concept and its purpose when supported.
8. For questions asking "why" or "how", explain the
   relevant reason or process using the available evidence.
9. For questions involving multiple specifications,
   include every requested value with its units.
10. Do not include unrelated specifications.
11. Do not repeat the same information.
12. Do not add headings or lengthy introductions.
13. If the passages do not contain enough information,
    respond exactly with: UNSUPPORTED
14. Add passage citations using [1], [2], etc.
15. Use only the passage numbers provided below.

ANSWER STYLE EXAMPLES:

Question: What is the motor rating of CX-20?

Answer:
The CX-20 uses a 1.5 kW (2.0 HP) motor. [1]

Question: What is LOTO?

Answer:
LOTO stands for Lockout/Tagout. It is a safety
procedure used during equipment servicing to prevent
accidental energising. It requires the main disconnect
switch to be physically locked in the OFF position. [1]

Question: What is the nominal belt speed and
full-load motor current?

Answer:
The nominal belt speed is 30.0 m/min, adjustable
between 12.0 and 48.0 m/min using the VFD-A20.
The motor's rated full-load current is 3.4 A at
400 V AC. [2]

Question: What is the price of CX-20?

Answer:
UNSUPPORTED

RETRIEVED PASSAGES:

{context}

QUESTION:
{question}

ANSWER:
"""


    # ---------------------------------------
    # 4. Generate answer
    # ---------------------------------------

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0,
                "num_predict": 80
            }
        )

        answer = response["message"]["content"].strip()
        print("\nDEBUG: RAW OLLAMA ANSWER:", repr(answer))

    except Exception as error:
        return {
            "answer": f"Answer generation failed: {error}",
            "citations": []
        }

    # ---------------------------------------
    # 5. Validate answer
    # ---------------------------------------

    # ---------------------------------------
# 5. Validate answer
# ---------------------------------------

    if not answer:
        return {
            "answer": INSUFFICIENT,
            "citations": []
        }

    if "UNSUPPORTED" in answer.upper():
        return {
            "answer": INSUFFICIENT,
            "citations": []
        }

    numbers = {
        int(number)
        for number in re.findall(r"\[(\d+)\]", answer)
        if 1 <= int(number) <= len(passages)
    }

    # If Ollama gives a valid answer without citations,
    # attach the citation from the strongest retrieved passage.
    if not numbers:
        numbers = {len(passages)}

    clean_answer = re.sub(
        r"\s*\[\d+\]",
        "",
        answer
    ).strip()

    if not clean_answer:
        return {
            "answer": INSUFFICIENT,
            "citations": []
        }

    # ---------------------------------------
    # 6. Prepare citations
    # ---------------------------------------

    citations = []

    for number in sorted(numbers):
        passage = passages[number - 1]

        citations.append({
            "source": passage.get("source", "Unknown PDF"),
            "page": passage.get("page", "?"),
            "text": passage.get("text", ""),
            "pdf_path": passage.get("pdf_path")
        })

    return {
        "answer": clean_answer,
        "citations": citations
    }
