"""Score one LawRAG search setting at a time."""


def first_hit(case, results, k):
    """Return the first matching position, or zero for a miss."""
    wanted = set(case["expected_sections"])
    if not case["expected_act"] or not wanted:
        raise ValueError(f"Missing source for {case['id']}")

    for rank, passage in enumerate(results[:k], start=1):
        same_act = passage["act"] == case["expected_act"]
        if same_act and wanted.intersection(passage["sections"]):
            return rank
    return 0


def evaluate(pairs, k=5):
    """Each pair contains one labelled question and its search response."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")

    seen = set()
    ranks = []
    false_accepts = []
    false_refusals = []

    for case, response in pairs:
        qid = case["id"]
        if qid in seen:
            raise ValueError(f"Duplicate question ID: {qid}")
        if len(response["results"]) < k:
            raise ValueError(f"Too few results for {qid}")
        seen.add(qid)

        passed = response["passes_threshold"]
        if case["answerable"]:
            ranks.append(first_hit(case, response["results"], k))
            if not passed:
                false_refusals.append(qid)
        elif passed:
            false_accepts.append(qid)

    if not ranks:
        raise ValueError("No answerable questions")

    hits = [rank for rank in ranks if rank > 0]
    errors = len(false_accepts) + len(false_refusals)
    return {
        f"hit_at_{k}": len(hits) / len(ranks),
        f"mrr_at_{k}": sum(1 / rank for rank in hits) / len(ranks),
        "decision_accuracy": (len(seen) - errors) / len(seen),
        "false_accepts": false_accepts,
        "false_refusals": false_refusals,
    }


def self_test():
    """Use four made-up questions so we know the correct scores."""
    correct = {"act": "IT", "sections": ["10", "10A"]}
    wrong = {"act": "RTI", "sections": ["10A"]}
    pairs = []

    # The target comes first, second, then goes missing.
    for i, rank in enumerate([1, 2, 0]):
        case = {
            "id": str(i),
            "answerable": True,
            "expected_act": "IT",
            "expected_sections": ["10A"],
        }
        results = [wrong] * 5
        if rank:
            results[rank - 1] = correct
        response = {"results": results, "passes_threshold": rank > 0}
        pairs.append((case, response))

    # An unsupported question incorrectly passes the cutoff.
    case = {"id": "3", "answerable": False}
    response = {"results": [wrong] * 5, "passes_threshold": True}
    pairs.append((case, response))

    scores = evaluate(pairs, k=5)
    assert scores["hit_at_5"] == 2 / 3
    assert scores["mrr_at_5"] == 0.5
    assert scores["decision_accuracy"] == 0.5
    assert scores["false_accepts"] == ["3"]
    assert scores["false_refusals"] == ["2"]

    print("All metric tests passed!")
    print(f"Hit@5: {scores['hit_at_5']:.4f}")
    print(f"MRR@5: {scores['mrr_at_5']:.4f}")
    print(f"Decision accuracy: {scores['decision_accuracy']:.4f}")
    print("False accepts:", scores["false_accepts"])
    print("False refusals:", scores["false_refusals"])


if __name__ == "__main__":
    self_test()
