"""Lossless wire compaction of large generated JSON schemas."""
from collections import Counter
import json

MIN_BYTES = 60


def _is_schema(node):
    # A "properties" mapping may itself own keys named type/enum/anyOf.
    return (isinstance(node.get("type"), str) or isinstance(node.get("enum"), list)
            or isinstance(node.get("anyOf"), list))


def with_refs(schema):
    """Move repeated subschemas to $defs/$ref; expansion restores the input exactly."""
    counts = Counter()

    def scan(node):
        if isinstance(node, dict):
            key = json.dumps(node, sort_keys=True)
            counts[key] += 1
            if counts[key] > 1:
                return
            node = node.values()
        elif not isinstance(node, list):
            return
        for value in node:
            scan(value)

    scan(schema)
    names, definitions = {}, {}

    def walk(node, top=False):
        if isinstance(node, list):
            return [walk(value) for value in node]
        if not isinstance(node, dict):
            return node
        key = json.dumps(node, sort_keys=True)
        if not top and counts[key] > 1 and len(key) > MIN_BYTES and _is_schema(node):
            if key not in names:
                names[key] = f"d{len(names)}"
                definitions[names[key]] = {name: walk(value) for name, value in node.items()}
            return {"$ref": "#/$defs/" + names[key]}
        return {name: walk(value) for name, value in node.items()}

    result = walk(schema, True)
    return {**result, "$defs": definitions} if definitions else result
