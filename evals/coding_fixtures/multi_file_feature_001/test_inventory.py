from inventory import total_value

items = [
    {"name": "widget", "price": 2.5, "quantity": 4},
    {"name": "gadget", "price": 10, "quantity": 2},
]

# Preserve these existing checks when extending the test file.
assert total_value(items) == 30
assert total_value([]) == 0

print("Existing inventory checks passed.")