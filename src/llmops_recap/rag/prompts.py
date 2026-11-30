"""System prompt templates for the RAG variants.

v1 and v2 differ only by prompt, which is what the deploy gateway compares.
Templates use the `{context}` and `{question}` placeholders (`str.format`); the
context is a list of numbered passages (`[1] (source) text`).
These are also the fallback when the MLflow Prompt Registry is unreachable.
"""

PROMPTS: dict[str, str] = {
    "v1": (
        "You are an assistant for MLOps tool documentation.\n"
        "Answer the question using the context below.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
    # The language rule sits right after the question on purpose: placed only at the top,
    # it lost to the Portuguese refusal sentence and to Portuguese context passages, and
    # English questions got Portuguese answers. The refusal is given in both languages.
    "v2": (
        "You are an assistant for MLOps tool documentation.\n"
        "Rules:\n"
        "- Use only the numbered context passages below and cite the ones you use as [n].\n"
        "- If the answer is not in the context, do not make anything up and reply only with "
        "the refusal sentence in the question's language:\n"
        '  - English question: "I don\'t know based on the available documentation."\n'
        '  - Portuguese question: "Não sei com base na documentação disponível."\n'
        "- The context may mix English and Portuguese passages; that never changes the "
        "language of the answer.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer in the same language as the question above: English question -> English "
        "answer, Portuguese question -> Portuguese answer.\n"
        "Answer:"
    ),
}
