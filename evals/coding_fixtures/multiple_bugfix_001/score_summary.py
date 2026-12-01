def summarize_scores(scores):
    return {
        "count": len(scores),
        "average": sum(scores) / (len(scores) - 1),
        "highest": min(scores),
    }


assert summarize_scores([2, 4, 6]) == {
    "count": 3,
    "average": 4,
    "highest": 6,
}

assert summarize_scores([10, 20]) == {
    "count": 2,
    "average": 15,
    "highest": 20,
}

print("All summary checks passed.")