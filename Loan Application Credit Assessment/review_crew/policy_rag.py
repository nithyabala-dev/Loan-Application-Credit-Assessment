def search_credit_policy(query: str) -> list[dict[str, str]]:
    """Return the local credit policy rules relevant to a query."""
    normalized = query.lower()
    rules = []

    if "dti" in normalized or "debt" in normalized:
        rules.append(
            {
                "policy_id": "POL-DT1-04",
                "rule": "Applications with DTI above 40 percent require cautious review or rejection.",
            }
        )

    if "score" in normalized or "credit" in normalized:
        rules.append(
            {
                "policy_id": "POL-SCORE-02",
                "rule": "Applications with a bureau score below 700 require rejection or enhanced review.",
            }
        )

    return rules
