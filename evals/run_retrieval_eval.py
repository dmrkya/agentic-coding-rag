import json
from pathlib import Path

from agentic_coding_rag.tools.documentation_search import search_documentation
from agentic_coding_rag.answer_generator import (
    format_context,
    generate_answer,
)
from judge import evaluate_answer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_CASES_PATH = PROJECT_ROOT / "evals" / "test_cases_compact.jsonl"
TOP_K = 5


def load_test_cases(path: Path) -> list[dict]:
    """Load one JSON test case from each non-empty JSONL line."""
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def normalize_source(source: str) -> str:
    """Normalize source paths so absolute and relative paths can be compared."""
    normalized = source.replace("\\", "/").strip()

    while normalized.startswith("./"):
        normalized = normalized[2:]

    return normalized.rstrip("/")


def source_matches(actual_source: str, expected_source: str) -> bool:
    """Match an expected relative path against a returned source path."""
    actual = normalize_source(actual_source)
    expected = normalize_source(expected_source)

    return actual == expected or actual.endswith(f"/{expected}")


def evaluate_retrieval(test_cases: list[dict]) -> None:
    """Measure retrieval quality and score abstention on unanswerable questions."""
    answerable_cases = [
        case for case in test_cases
        if case.get("answerable", True)
    ]
    unanswerable_cases = [
        case for case in test_cases
        if not case.get("answerable", True)
    ]

    if not answerable_cases:
        raise ValueError("The test set contains no answerable cases.")

    hit_count = 0
    reciprocal_ranks = []
    source_recalls = []
    correct_abstentions = 0

    for case in test_cases:
        passages = search_documentation(
            case["question"],
            limit=TOP_K,
        )

        retrieved_sources = [passage.source for passage in passages]
        scores = [
            passage.score
            for passage in passages
            if passage.score is not None
        ]
        best_score = max(scores, default=None)

        print(f"\n[{case['id']}]")
        print(f"Question: {case['question']}")
        print(f"Retrieved sources: {retrieved_sources}")
        print(
            f"Best similarity score: {best_score:.3f}"
            if best_score is not None
            else "Best similarity score: unavailable"
        )

        context = format_context(passages)
        answer = generate_answer(case["question"], passages)

        judge_result = evaluate_answer(
            question=case["question"],
            retrieved_context=context,
            expected_facts=case.get("expected_facts", []),
            expected_answerable=case.get("answerable", True),
            answer=answer,
        )

        print(f"Answer:\n{answer}")
        print(f"Judge evaluation: {judge_result}")

        if not case.get("answerable", True):
            abstained = not passages
            correct_abstentions += int(abstained)
            print(f"Correct abstention: {abstained}")
            continue

        expected_sources = case.get("expected_sources", [])
        if not expected_sources:
            raise ValueError(
                f"Answerable case '{case['id']}' has no expected_sources."
            )

        matched_sources = [
            expected
            for expected in expected_sources
            if any(
                source_matches(actual, expected)
                for actual in retrieved_sources
            )
        ]

        hit = bool(matched_sources)
        hit_count += int(hit)
        source_recalls.append(
            len(matched_sources) / len(expected_sources)
        )

        first_relevant_rank = next(
            (
                rank
                for rank, actual in enumerate(retrieved_sources, start=1)
                if any(
                    source_matches(actual, expected)
                    for expected in expected_sources
                )
            ),
            None,
        )

        reciprocal_ranks.append(
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0
        )

        print(f"Expected sources: {expected_sources}")
        print(f"Hit@{TOP_K}: {hit}")

    case_count = len(answerable_cases)

    print("\n=== Retrieval evaluation ===")
    print(f"Answerable cases: {case_count}")
    print(
        f"Correct abstentions: "
        f"{correct_abstentions}/{len(unanswerable_cases)}"
    )
    print(f"Hit@{TOP_K}: {hit_count / case_count:.3f}")
    print(
        f"Source Recall@{TOP_K}: "
        f"{sum(source_recalls) / case_count:.3f}"
    )
    print(
        f"MRR@{TOP_K}: "
        f"{sum(reciprocal_ranks) / case_count:.3f}"
    )




if __name__ == "__main__":
    cases = load_test_cases(TEST_CASES_PATH)
    evaluate_retrieval(cases)