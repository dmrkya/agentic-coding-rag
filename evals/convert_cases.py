import json
from pathlib import Path


source_path = Path(__file__).with_name("test_cases.jsonl")
output_path = Path(__file__).with_name("test_cases_compact.jsonl")

text = source_path.read_text(encoding="utf-8")
decoder = json.JSONDecoder()
records = []
position = 0

while position < len(text):
    while position < len(text) and text[position].isspace():
        position += 1

    if position >= len(text):
        break

    record, position = decoder.raw_decode(text, position)
    records.append(record)

output_path.write_text(
    "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
    encoding="utf-8",
)

print(f"Converted {len(records)} records to {output_path.name}")