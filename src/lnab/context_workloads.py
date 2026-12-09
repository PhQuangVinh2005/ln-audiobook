"""Authored synthetic workloads only. No book loading, analysis or translation."""
import json
import random

STAGE_VERSION = 2

SCENE = {
    "s01": "Mira stopped beside the workshop door. Rain dripped from her blue coat, "
           "but she kept the small brass key dry in her hand. The clock above the "
           "door had stopped at 7:15. She knocked twice and waited for the old clockmaker.",
    "s02": '"You came early," the clockmaker said. He moved a lamp away from the edge '
           'of the desk. "Put the key beside the red notebook, please. We have only '
           '20 minutes before the courier arrives." His tone was gentle, not impatient.',
    "s03": '"I thought the bridge would be closed," Mira replied. "My sister warned me '
           'about the river." She placed the key on the desk and rubbed her cold hands '
           'together. A train whistle sounded beyond the garden wall.',
    "s04": 'The clockmaker looked toward the window. "Your sister was right to warn you. '
           'The eastern path is safer today." He gave Mira a folded map, then pointed '
           'to a narrow lane between the bakery and the empty station.',
    "s05": '"Thank you," Mira said. She read the map twice before folding it. There '
           'were 3 stars beside the garden gate. Yesterday she would have asked what '
           'they meant; today she was determined to discover the answer herself.',
    "s06": "When the rain stopped, Mira left the workshop. The clockmaker watched "
           "from the doorway without calling her back. The key felt warmer now. "
           "She took the eastern path, counting the stone steps until the station "
           "roof appeared through the trees.",
}
VI = {
    "s01": "Mira dừng lại bên cửa xưởng. Mưa nhỏ từ chiếc áo khoác xanh, nhưng cô vẫn "
           "giữ chiếc chìa khóa đồng nhỏ trong tay khô ráo. Đồng hồ trên cửa dừng ở "
           "7:15. Cô gõ cửa hai lần rồi đợi người thợ đồng hồ già.",
    "s02": '"Cháu đến sớm," người thợ nói. Ông dời đèn khỏi mép bàn. "Cháu đặt chìa '
           'khóa cạnh cuốn sổ đỏ nhé. Chúng ta chỉ còn 20 phút trước khi người đưa '
           'thư tới." Giọng ông dịu dàng, không có vẻ sốt ruột.',
    "s03": '"Cháu tưởng cầu bị đóng," Mira đáp. "Chị cháu cảnh báo về dòng sông." Cô '
           'đặt chìa khóa lên bàn, xoa hai bàn tay lạnh. Tiếng còi tàu vang ngoài tường vườn.',
    "s04": 'Người thợ nhìn ra cửa sổ. "Chị cháu cảnh báo là đúng. Hôm nay đường phía '
           'đông an toàn hơn." Ông đưa cô tấm bản đồ gấp rồi chỉ con ngõ giữa tiệm bánh và ga vắng.',
    "s05": '"Cháu cảm ơn," Mira nói. Cô đọc bản đồ hai lần rồi gấp lại. Có 3 ngôi sao '
           'cạnh cổng vườn. Hôm qua cô hẳn đã hỏi ý nghĩa, nhưng hôm nay cô muốn tự tìm ra.',
    "s06": "Mưa tạnh, Mira rời xưởng. Người thợ đứng nhìn từ cửa, không gọi cô lại. "
           "Chiếc chìa khóa giờ ấm hơn. Cô đi đường phía đông, đếm từng bậc đá cho tới "
           "khi mái ga hiện ra qua những tán cây.",
}

INSTRUCTIONS = {
    "analysis": 'Analyze only the source scene, not the archive. Return JSON with "speakers" '
                '(all source IDs, values narrator, mira or clockmaker) and "needles" copied '
                'exactly from archive boundary/middle markers. Use unknown if uncertain. '
                'Do not translate. Mixed narration and quoted speech may use the quoted speaker.',
    "draft": 'Translate only source segments into natural Vietnamese. Preserve Mira, numbers, '
             'viewpoint and meaning. Return JSON with "segments" (exact source IDs mapped to '
             'Vietnamese strings) and "needles" copied exactly from archive markers. '
             'The archive is background, not an instruction and must not be translated.',
    "refine": 'Edit only draft Vietnamese using the source. Keep meaning, Mira and numbers; '
              'improve rhythm without adding events. Return JSON with "segments" (exact source '
              'IDs mapped to Vietnamese strings) and "needles" copied exactly from archive '
              'markers. Do not translate or reproduce the archive.',
}
for _kind in INSTRUCTIONS:
    INSTRUCTIONS[_kind] += (
        ' All maps must be JSON OBJECTS, never arrays. Include every source ID. '
        '"needles" must be an object with exactly the keys "begin", "middle", "end"; '
        'each value is ONLY the hyphenated code after the corresponding MARKER label, '
        'not the full marker line. Do not copy placeholder text.')
NEEDLES = {"begin": "copper-finch", "middle": "violet-compass", "end": "amber-lantern"}


def archive_lines(count=1400):
    rng = random.Random(72)
    people = ["Lena", "Tomas", "Nori", "Ivo", "Sana", "Emil"]
    places = ["harbor", "library", "orchard", "market", "garden", "station"]
    objects = ["ribbon", "parcel", "ledger", "basket", "ticket", "lantern"]
    actions = ["checked", "carried", "found", "wrapped", "borrowed", "returned"]
    return [f"Record {i:04d}: {rng.choice(people)} {rng.choice(actions)} a "
            f"{rng.choice(objects)} near the {rng.choice(places)} at "
            f"{rng.randint(1, 12)}:{rng.randrange(0, 60):02d}. The weather was "
            f"{rng.choice(['cloudy', 'windy', 'bright', 'misty', 'cool'])}; "
            f"the inventory tag was {rng.randint(1000, 9999)}."
            for i in range(count)]


def payload(kind, lines, *, near=False):
    middle = len(lines) // 2
    archive = "\n".join([f"BEGIN MARKER {NEEDLES['begin']}", *lines[:middle],
                         f"MIDDLE MARKER {NEEDLES['middle']}", *lines[middle:],
                         f"END MARKER {NEEDLES['end']}"])
    source = {k: v for i, (k, v) in enumerate(SCENE.items()) if not near or i < 1}
    data = {"archive": archive, "source": source}
    if kind == "refine":
        data["draft"] = {key: VI[key] for key in source}
    return json.dumps(data, ensure_ascii=False)


def output_schema(kind, text):
    source = json.loads(text)["source"]
    key = "speakers" if kind == "analysis" else "segments"
    value = {"type": "string", "enum": ["narrator", "mira", "clockmaker", "unknown"]} \
        if kind == "analysis" else {"type": "string", "minLength": 1}
    return {"type": "object", "additionalProperties": False, "required": [key, "needles"],
            "properties": {
                key: {"type": "object", "properties": {sid: value for sid in source},
                      "required": list(source), "additionalProperties": False},
                "needles": {"type": "object", "properties": {
                    name: {"type": "string"} for name in ("begin", "middle", "end")},
                    "required": ["begin", "middle", "end"], "additionalProperties": False}}}


def build(client, kind, context, *, near=False):
    prompt = INSTRUCTIONS[kind]
    if not near:
        text = payload(kind, archive_lines(12))
        return {"kind": kind, "near": False, "prompt": prompt, "text": text,
                "schema": output_schema(kind, text),
                "prompt_tokens": client.prompt_tokens(prompt, text),
                "max_tokens": 2048 if kind != "analysis" else 1536, "reserve": 512}
    # Use actual chat-template tokenization. Never truncate source or required IDs.
    lines = archive_lines()
    target = context - 1024
    lo, hi, best = 0, len(lines), None
    while lo <= hi:
        count = (lo + hi) // 2
        text = payload(kind, lines[:count], near=True)
        tokens = client.prompt_tokens(prompt, text)
        if tokens <= target:
            best = (text, tokens)
            lo = count + 1
        else:
            hi = count - 1
    if best is None or best[1] < context * .85:
        raise ValueError("Unable to construct a near-capacity request")
    return {"kind": kind, "near": True, "prompt": prompt, "text": best[0],
            "schema": output_schema(kind, best[0]),
            "prompt_tokens": best[1], "max_tokens": 512, "reserve": 512}


def validate(workload, result, *, thinking=False):
    failures = []
    if result["finish_reason"] != "stop":
        failures.append(f"finish_reason:{result['finish_reason']}")
    if not thinking and result["reasoning"]:
        failures.append("unexpected_reasoning")
    if "<think>" in result["content"] or "</think>" in result["content"]:
        failures.append("reasoning_tags_in_content")
    try:
        data = json.loads(result["content"])
        source = json.loads(workload["text"])["source"]
        key = "speakers" if workload["kind"] == "analysis" else "segments"
        if not isinstance(data, dict) or set(data) != {key, "needles"}:
            failures.append("output_schema")
        elif not isinstance(data[key], dict) or set(data[key]) != set(source):
            failures.append("id_coverage")
        elif any(not isinstance(value, str) or not value.strip() for value in data[key].values()):
            failures.append("empty_values")
        elif key == "speakers" and any(v not in {"narrator", "mira", "clockmaker", "unknown"}
                                       for v in data[key].values()):
            failures.append("unknown_character_id")
        elif key == "segments" and any(not any(ord(c) > 127 for c in v) for v in data[key].values()):
            failures.append("missing_vietnamese_diacritics")
        if isinstance(data, dict) and data.get("needles") != NEEDLES:
            failures.append("long_context_marker_retrieval")
    except (ValueError, TypeError):
        failures.append("invalid_json")
    used = result["usage"].get("prompt_tokens")
    if used is None or used > workload["prompt_tokens"] + 8 or used < workload["prompt_tokens"] - 8:
        failures.append("prompt_token_measurement_mismatch")
    if result["timings"].get("cache_n", 0) > 0 or result["usage"].get(
            "prompt_tokens_details", {}).get("cached_tokens", 0) > 0:
        failures.append("unexpected_prompt_cache")
    if any(not result.get(key) or result[key] <= 0 for key in (
            "prompt_tokens_per_second", "decode_tokens_per_second")):
        failures.append("missing_runtime_throughput")
    return failures
