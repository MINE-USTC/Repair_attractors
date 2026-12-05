from __future__ import annotations


def base_prompt(query: str, lang: str = "") -> str:
    return prompt_text("P0", query, lang)


def prompt_for_scoring(query: str) -> str:
    """Original P0 prompt used for the paper generation/evaluation runs."""
    return f"Answer with a short entity name only.\nQuestion: {query}\nAnswer:"


def prompt_text(prompt_id: str, query: str, lang: str = "") -> str:
    if prompt_id == "P0":
        return prompt_for_scoring(query)
    if prompt_id == "P1":
        return f"Question: {query}\nShort answer:"
    if prompt_id == "P2":
        return query
    if prompt_id == "P3":
        return f"Complete the answer:\n{query}\nAnswer:"
    if prompt_id == "P4":
        if lang == "zh":
            return f"请只回答一个简短实体名称。\n问题：{query}\n答案："
        if lang == "it":
            return f"Rispondi solo con un breve nome di entita.\nDomanda: {query}\nRisposta:"
        return f"Answer only with a short entity name.\nQuestion: {query}\nAnswer:"
    if prompt_id == "P5":
        return f"Do not explain. Return only the entity.\n{query}\nThe answer is:"
    if prompt_id == "P6":
        return f"User: {query}\nAssistant:"
    if prompt_id == "P7":
        return f"Think carefully. Answer with one concise entity only.\nQuestion: {query}\nAnswer:"
    if prompt_id == "P8":
        return f"{query}\nAnswer:"
    raise ValueError(f"unknown prompt_id={prompt_id}")


def promptaug_prompt(query: str, lang: str = "") -> str:
    return (
        "Answer with only the final entity. Follow the relation path exactly and do not explain.\n"
        f"Question: {query}\nAnswer:"
    )


def relation_explicit_prompt(query: str, relation: str, lang: str = "") -> str:
    return (
        f"Relation chain: {relation}.\n"
        "Return only the entity that satisfies this exact relation chain.\n"
        f"Question: {query}\nAnswer:"
    )
