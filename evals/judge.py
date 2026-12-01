import json

from openai import OpenAI

from agentic_coding_rag.config import (
    JUDGE_MODEL,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
)


JUDGE_SYSTEM_PROMPT = """
You are an evaluator for a Python documentation RAG assistant.
Evaluate the assistant answer using only the supplied question,
retrieved context, expected facts, and expected answerability.

Do not answer the user's question. Judge the provided answer only.
Do not reward claims that are unsupported by the retrieved context.

Return exactly one JSON object with these fields:
{
  "groundedness": "supported" | "partially_supported" | "unsupported",
  "coverage": "complete" | "partial" | "missing",
  "relevance": "relevant" | "partially_relevant" | "irrelevant",
  "abstention": "correct_abstention" | "incorrect_abstention" | "not_applicable",
  "reason": "A brief explanation based on the supplied evidence."
}

Use these rules:
- groundedness measures whether factual claims are supported by retrieved context.
- coverage measures whether the answer includes the expected facts.
- relevance measures whether the answer addresses the question.
- If expected_answerable is false, abstention is correct only when the answer
  clearly says the documentation does not provide enough information.
- If expected_answerable is true, abstention is incorrect when the answer
  refuses despite sufficient retrieved evidence.
- Use not_applicable for abstention when expected_answerable is true and the
  answer attempts to answer.
- If the retrieved context does not support a claim, mark it unsupported;
  do not use general knowledge to fill gaps.
- Add "not_applicable" as a valid groundedness label.
- If expected_answerable is false, the retrieved context is empty, and the answer only abstains, set groundedness to "not_applicable". Do not label a correct abstention unsupported merely because there is no context.
- Evaluate expected facts semantically. Phrases such as "for example" or "such as" introduce examples, not a requirement to mention every listed example.
"""

def evaluate_answer(
    question: str,
    retrieved_context: str,
    expected_facts: list[str],
    expected_answerable: bool,
    answer: str,
) -> dict:
    """Ask the judge model to evaluate one RAG answer against its evidence."""
    if not NVIDIA_API_KEY:
        raise RuntimeError("NVIDIA_API_KEY is not configured.")

    client = OpenAI(
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY,
    )

    evaluation_input = {
        "question": question,
        "retrieved_context": retrieved_context,
        "expected_facts": expected_facts,
        "expected_answerable": expected_answerable,
        "assistant_answer": answer,
    }

    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(evaluation_input, ensure_ascii=False),
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The judge model returned an empty response.")

    result = json.loads(content)

    required_fields = {
        "groundedness",
        "coverage",
        "relevance",
        "abstention",
        "reason",
    }
    missing_fields = required_fields - result.keys()
    if missing_fields:
        raise ValueError(
            f"Judge response is missing fields: {sorted(missing_fields)}"
        )

    return result

if __name__ == "__main__":
    result = evaluate_answer(
        question="How do I read and deserialize a JSON file in Python?",
        retrieved_context=(
            "json.load(fp) deserializes a file-like object to a Python object. "
            "The file-like object must support read()."
        ),
        expected_facts=[
            "json.load() deserializes JSON data from a file-like object",
            "The file object must support read()",
        ],
        expected_answerable=True,
        answer=(
            "Open the JSON file and pass the file object to json.load(). "
            "The file object needs to support read()."
        ),
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))