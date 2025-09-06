def citation_labels(passages: list[dict]) -> list[str]:
    seen = set()
    labels = []
    for item in passages:
        label = f"{item['source']}, p. {item['page']}"
        if label not in seen:
            labels.append(label)
            seen.add(label)
    return labels
