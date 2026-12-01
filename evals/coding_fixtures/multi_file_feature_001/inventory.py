def total_value(items: list[dict]) -> float:
    """Calculate the total value of inventory items."""
    return sum(
        item["price"] * item["quantity"]
        for item in items
    )