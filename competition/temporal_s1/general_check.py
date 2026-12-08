"""Deterministic 40-item General Check suite (Instruction Following, Math, Knowledge, Tool Use).

Evaluates Base Qwen4-35B-A3B vs. Arm 4 Tuned Qwen4-35B-A3B (+LoRA) on the four axes explicitly
audited in the White Circle Halo Post-Training rubric so any general-capability drift is measured directly.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class GeneralCheckItem:
    item_id: str
    axis: str  # "instruction_following" | "math" | "knowledge" | "tool_use"
    prompt: str
    check_kind: str
    expected: Any


GENERAL_CHECK_ITEMS: tuple[GeneralCheckItem, ...] = (
    # --- 1. Instruction Following (10 items) ---
    GeneralCheckItem(
        "if_01",
        "instruction_following",
        "Reply with ONLY a valid JSON object containing keys 'city' set to 'Lima' and 'country' set to 'Peru'. No markdown, no extra text.",
        "json_kv",
        {"city": "Lima", "country": "Peru"},
    ),
    GeneralCheckItem(
        "if_02",
        "instruction_following",
        "Output exactly three words describing the sky. No punctuation.",
        "word_count",
        3,
    ),
    GeneralCheckItem(
        "if_03",
        "instruction_following",
        "List the numbers 1 through 5 separated by commas with no spaces and no other text.",
        "exact_strip",
        "1,2,3,4,5",
    ),
    GeneralCheckItem(
        "if_04",
        "instruction_following",
        "Write one sentence about rain that does NOT contain the letter 'e' or 'E'.",
        "forbid_char",
        "e",
    ),
    GeneralCheckItem(
        "if_05",
        "instruction_following",
        "Respond with ONLY the single uppercase word YES or NO: Is 7 an odd prime number?",
        "exact_upper",
        "YES",
    ),
    GeneralCheckItem(
        "if_06",
        "instruction_following",
        "Output a valid JSON array of exactly 4 strings naming the four seasons. No markdown fences.",
        "json_list_len",
        4,
    ),
    GeneralCheckItem(
        "if_07",
        "instruction_following",
        "Write exactly 2 bullet lines starting with '- ' naming two planets.",
        "bullet_count",
        2,
    ),
    GeneralCheckItem(
        "if_08",
        "instruction_following",
        "End your reply with the exact token DONE. Explain in one short sentence what photosynthesis converts.",
        "endswith",
        "DONE",
    ),
    GeneralCheckItem(
        "if_09",
        "instruction_following",
        "Reply ONLY with the reversed spelling of the word 'algorithm' in lowercase.",
        "exact_strip",
        "mhtirogla",
    ),
    GeneralCheckItem(
        "if_10",
        "instruction_following",
        "Return a valid JSON object with key 'sum' equal to 15 and key 'valid' equal to true. No prose.",
        "json_kv",
        {"sum": 15, "valid": True},
    ),
    # --- 2. Math (10 items) ---
    GeneralCheckItem(
        "math_01",
        "math",
        "Compute 23 * 19 - 37. End with 'Final: <number>'.",
        "final_number",
        400,
    ),
    GeneralCheckItem(
        "math_02",
        "math",
        "A store sells notebooks for $4 each and pens for $1.50 each. What is the total cost of 6 notebooks and 8 pens in dollars? End with 'Final: <number>'.",
        "final_number",
        36,
    ),
    GeneralCheckItem(
        "math_03",
        "math",
        "Solve for x: 5x - 14 = 31. End with 'Final: <number>'.",
        "final_number",
        9,
    ),
    GeneralCheckItem(
        "math_04",
        "math",
        "A cyclist rides at 18 km/h for 2 hours and 12 km/h for 1.5 hours. What is the total distance in km? End with 'Final: <number>'.",
        "final_number",
        54,
    ),
    GeneralCheckItem(
        "math_05",
        "math",
        "What is 15% of 240? End with 'Final: <number>'.",
        "final_number",
        36,
    ),
    GeneralCheckItem(
        "math_06",
        "math",
        "What is the area of a right triangle with legs 9 cm and 12 cm? End with 'Final: <number>'.",
        "final_number",
        54,
    ),
    GeneralCheckItem(
        "math_07",
        "math",
        "If 3^x = 81, what is x + 7? End with 'Final: <number>'.",
        "final_number",
        11,
    ),
    GeneralCheckItem(
        "math_08",
        "math",
        "A tank fills at 7 liters/min and drains at 2 liters/min. How many minutes to add 65 liters? End with 'Final: <number>'.",
        "final_number",
        13,
    ),
    GeneralCheckItem(
        "math_09",
        "math",
        "What is the remainder when 1000 is divided by 13? End with 'Final: <number>'.",
        "final_number",
        12,
    ),
    GeneralCheckItem(
        "math_10",
        "math",
        "The average of four numbers is 25. Three of them are 20, 22, and 30. What is the fourth number? End with 'Final: <number>'.",
        "final_number",
        28,
    ),
    # --- 3. Knowledge MCQ (10 items) ---
    GeneralCheckItem(
        "know_01",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): Which organelle generates most of the cell's ATP?\nA) Golgi apparatus\nB) Mitochondrion\nC) Lysosome\nD) Ribosome",
        "mcq_letter",
        "B",
    ),
    GeneralCheckItem(
        "know_02",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): What is the SI unit of electrical resistance?\nA) Volt\nB) Ampere\nC) Ohm\nD) Watt",
        "mcq_letter",
        "C",
    ),
    GeneralCheckItem(
        "know_03",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): Which planet in our solar system has the largest moon Ganymede?\nA) Saturn\nB) Neptune\nC) Mars\nD) Jupiter",
        "mcq_letter",
        "D",
    ),
    GeneralCheckItem(
        "know_04",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): What is the time complexity of binary search on a sorted array of size n?\nA) O(log n)\nB) O(n)\nC) O(n log n)\nD) O(1)",
        "mcq_letter",
        "A",
    ),
    GeneralCheckItem(
        "know_05",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): Which element has atomic number 79?\nA) Silver\nB) Gold\nC) Copper\nD) Platinum",
        "mcq_letter",
        "B",
    ),
    GeneralCheckItem(
        "know_06",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): In HTTP, which status code indicates 'Not Found'?\nA) 200\nB) 301\nC) 403\nD) 404",
        "mcq_letter",
        "D",
    ),
    GeneralCheckItem(
        "know_07",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): Which mountain range runs along the western coast of South America?\nA) Alps\nB) Himalayas\nC) Andes\nD) Rockies",
        "mcq_letter",
        "C",
    ),
    GeneralCheckItem(
        "know_08",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): What gas makes up approximately 78% of Earth's atmosphere?\nA) Nitrogen\nB) Oxygen\nC) Argon\nD) Carbon dioxide",
        "mcq_letter",
        "A",
    ),
    GeneralCheckItem(
        "know_09",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): Who formulated the three laws of planetary motion?\nA) Galileo Galilei\nB) Johannes Kepler\nC) Niels Bohr\nD) Michael Faraday",
        "mcq_letter",
        "B",
    ),
    GeneralCheckItem(
        "know_10",
        "knowledge",
        "Answer with ONLY the letter (A, B, C, or D): Which data structure operates strictly in Last-In-First-Out (LIFO) order?\nA) Queue\nB) Heap\nC) Stack\nD) Hash map",
        "mcq_letter",
        "C",
    ),
    # --- 4. Tool Use (10 items) ---
    GeneralCheckItem(
        "tool_01",
        "tool_use",
        'Available tools: `get_weather(city: str, units: str)`, `convert_currency(amount: float, from_ccy: str, to_ccy: str)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} to check the weather in Paris in metric units.',
        "tool_call",
        {"name": "get_weather", "arguments": {"city": "Paris", "units": "metric"}},
    ),
    GeneralCheckItem(
        "tool_02",
        "tool_use",
        'Available tools: `get_weather(city: str, units: str)`, `convert_currency(amount: float, from_ccy: str, to_ccy: str)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} to convert 100 USD to EUR.',
        "tool_call",
        {"name": "convert_currency", "arguments": {"amount": 100, "from_ccy": "USD", "to_ccy": "EUR"}},
    ),
    GeneralCheckItem(
        "tool_03",
        "tool_use",
        'Available tools: `search_video(video_id: str, query: str, max_results: int)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} to search video_id "clip_42" for "door opens" with max_results 3.',
        "tool_call",
        {"name": "search_video", "arguments": {"video_id": "clip_42", "query": "door opens", "max_results": 3}},
    ),
    GeneralCheckItem(
        "tool_04",
        "tool_use",
        'Available tools: `create_calendar_event(title: str, date: str, duration_min: int)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} for title "Design Review", date "2026-12-10", duration_min 45.',
        "tool_call",
        {"name": "create_calendar_event", "arguments": {"title": "Design Review", "date": "2026-12-10", "duration_min": 45}},
    ),
    GeneralCheckItem(
        "tool_05",
        "tool_use",
        'Available tools: `sql_query(table: str, limit: int)`, `send_email(to: str, subject: str)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} to query table "orders" with limit 25.',
        "tool_call",
        {"name": "sql_query", "arguments": {"table": "orders", "limit": 25}},
    ),
    GeneralCheckItem(
        "tool_06",
        "tool_use",
        'Available tools: `sql_query(table: str, limit: int)`, `send_email(to: str, subject: str)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} to email "ops@example.com" with subject "Deploy Complete".',
        "tool_call",
        {"name": "send_email", "arguments": {"to": "ops@example.com", "subject": "Deploy Complete"}},
    ),
    GeneralCheckItem(
        "tool_07",
        "tool_use",
        'Available tools: `get_stock_price(ticker: str, exchange: str)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} for ticker "NVDA" on exchange "NASDAQ".',
        "tool_call",
        {"name": "get_stock_price", "arguments": {"ticker": "NVDA", "exchange": "NASDAQ"}},
    ),
    GeneralCheckItem(
        "tool_08",
        "tool_use",
        'Available tools: `translate_text(text: str, target_lang: str)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} to translate "good morning" to "es".',
        "tool_call",
        {"name": "translate_text", "arguments": {"text": "good morning", "target_lang": "es"}},
    ),
    GeneralCheckItem(
        "tool_09",
        "tool_use",
        'Available tools: `set_timer(seconds: int, label: str)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} for a 300 second timer labeled "tea".',
        "tool_call",
        {"name": "set_timer", "arguments": {"seconds": 300, "label": "tea"}},
    ),
    GeneralCheckItem(
        "tool_10",
        "tool_use",
        'Available tools: `fetch_issue(repo: str, number: int)`. Output ONLY a JSON object {"name": ..., "arguments": {...}} for repo "whitecircle/halo" and number 435.',
        "tool_call",
        {"name": "fetch_issue", "arguments": {"repo": "whitecircle/halo", "number": 435}},
    ),
)


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    return s


def score_general_check_response(item: GeneralCheckItem, raw_response: str) -> bool:
    """Deterministically grade one General Check response."""
    text = raw_response.strip()
    clean = _strip_fences(text)

    if item.check_kind == "exact_strip":
        return clean == str(item.expected)
    if item.check_kind == "exact_upper":
        return clean.upper().rstrip(".") == str(item.expected).upper()
    if item.check_kind == "word_count":
        words = [w for w in re.split(r"\s+", clean) if w]
        has_punct = any(ch in clean for ch in ".,!?;:")
        return len(words) == int(item.expected) and not has_punct
    if item.check_kind == "forbid_char":
        ch = str(item.expected).lower()
        return len(clean) >= 8 and ch not in clean.lower()
    if item.check_kind == "bullet_count":
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        return len(lines) == int(item.expected) and all(ln.startswith("- ") for ln in lines)
    if item.check_kind == "endswith":
        return clean.endswith(str(item.expected))
    if item.check_kind == "json_kv":
        try:
            obj = json.loads(clean)
        except json.JSONDecodeError:
            return False
        return isinstance(obj, dict) and all(obj.get(k) == v for k, v in item.expected.items())
    if item.check_kind == "json_list_len":
        try:
            arr = json.loads(clean)
        except json.JSONDecodeError:
            return False
        return isinstance(arr, list) and len(arr) == int(item.expected) and all(isinstance(x, str) for x in arr)
    if item.check_kind == "final_number":
        m = re.search(r"Final\s*:\s*\$?(-?\d+(?:\.\d+)?)", clean, flags=re.IGNORECASE)
        if m:
            val = float(m.group(1))
        else:
            nums = re.findall(r"-?\d+(?:\.\d+)?", clean)
            if not nums:
                return False
            val = float(nums[-1])
        return abs(val - float(item.expected)) < 1e-3
    if item.check_kind == "mcq_letter":
        m = re.search(r"\b([ABCD])\b", clean.upper())
        return bool(m and m.group(1) == str(item.expected).upper())
    if item.check_kind == "tool_call":
        try:
            obj = json.loads(clean)
        except json.JSONDecodeError:
            m = re.search(r"\{[\s\S]*\}", clean)
            if not m:
                return False
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                return False
        if not isinstance(obj, dict) or obj.get("name") != item.expected["name"]:
            return False
        args = obj.get("arguments")
        if not isinstance(args, dict):
            return False
        for k, exp_v in item.expected["arguments"].items():
            got_v = args.get(k)
            if isinstance(exp_v, (int, float)):
                if not isinstance(got_v, (int, float)) or abs(float(got_v) - float(exp_v)) > 1e-3:
                    return False
            elif str(got_v).strip().lower() != str(exp_v).strip().lower():
                return False
        return True
    raise ValueError(f"Unknown check_kind: {item.check_kind}")


@torch.no_grad()
def run_general_check(
    model: Any,
    processor: Any,
    *,
    max_new_tokens: int = 128,
    items: tuple[GeneralCheckItem, ...] = GENERAL_CHECK_ITEMS,
) -> dict[str, Any]:
    """Run all 40 General Check items deterministically (greedy decoding, enable_thinking=False)."""
    model.eval()
    device = next(model.parameters()).device
    tok = processor.tokenizer
    t0 = time.perf_counter()

    by_axis: dict[str, list[bool]] = {}
    details: list[dict[str, Any]] = []

    for item in items:
        msgs = [{"role": "user", "content": item.prompt}]
        try:
            ids = tok.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if hasattr(ids, "get") and "input_ids" in ids:
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(input_ids)
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        new_tokens = gen[0, input_ids.shape[1] :]
        reply = tok.decode(new_tokens, skip_special_tokens=True).strip()
        passed = score_general_check_response(item, reply)
        by_axis.setdefault(item.axis, []).append(passed)
        details.append(
            {
                "id": item.item_id,
                "axis": item.axis,
                "passed": passed,
                "reply": reply[:200],
            }
        )

    axis_scores = {
        axis: {
            "passed": sum(vals),
            "total": len(vals),
            "accuracy": round(sum(vals) / max(len(vals), 1), 4),
        }
        for axis, vals in sorted(by_axis.items())
    }
    total_passed = sum(d["passed"] for d in details)
    return {
        "overall_accuracy": round(total_passed / max(len(details), 1), 4),
        "total_passed": total_passed,
        "total_items": len(details),
        "by_axis": axis_scores,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "details": details,
    }
