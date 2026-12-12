"""Per-query retrieval and independent consistency verification."""

import json
import re
import unicodedata

from primo.paths import REPO_ROOT


def _normalize(value):
    text = unicodedata.normalize("NFKC", value).strip().strip(" `*<>").casefold()
    return re.sub("[–−‑]", "-", text)


def _parse(text, drug, allowed, limit, pair=None):
    text = text.replace("**", "").replace("`", "").strip()
    header = re.search(r"Target Drug:\s*(.*?)\s*\|\s*Cell Type:\s*([^\n]+)", text, re.I)
    if not header or any(_normalize(header[i]) != _normalize(drug[key])
                         for i, key in [(1, "drug_name"), (2, "cell_type")]):
        raise ValueError("Missing or mismatched retrieval target")
    section = "Selected Drugs" if pair is None else "Verified Drugs"
    lead, body = re.split(section + r"\s*:", text, maxsplit=1, flags=re.I)
    reason = re.split("Reasoning:|Consistency Summary:", lead, flags=re.I)[-1].strip()
    if not reason or reason == lead.strip():
        raise ValueError("Missing rationale")
    lookup = {_normalize(name): name for name in allowed}
    scores = {}
    for line in body.split("===")[0].strip().splitlines():
        line = line.strip()
        if not line or _normalize(line.lstrip("- ")).rstrip(".") in ("none", "none available"):
            continue
        fields = [v.strip() for v in line.split("|", 2)]
        name = lookup.get(_normalize(re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", fields[0])))
        if not name or name in scores or len(fields) < 2:
            raise ValueError("Invalid or duplicate candidate")
        label = "Confidence" if pair is None else "Consistency Score"
        match = re.fullmatch(label + r"\s*:\s*(\d+(?:\.\d+)?)(?:\s*/\s*10)?\.?", fields[1], re.I)
        if not match or float(match[1]) > 10:
            raise ValueError("Invalid score")
        score = float(match[1])
        if pair is not None:
            if len(fields) != 3 or not fields[2].lower().startswith("reason:"):
                raise ValueError("Missing verification rationale")
            if score not in (0, 1 if all(name in run for run in pair) else 0.5):
                raise ValueError("Inconsistent verification score")
        scores[name] = score
    if pair is None:
        if not scores and "none" not in body.lower():
            raise ValueError("Empty retrieval")
        if len(scores) > limit or list(scores.values()) != sorted(scores.values(), reverse=True):
            raise ValueError("Invalid candidate count or ranking")
    elif set(scores) != set(pair[0]).union(pair[1]):
        raise ValueError("Verification must cover the selected candidates")
    return scores, reason


def retrieve_verified(call, drug, names, template, limit=3):
    if limit < 1:
        raise ValueError("max_candidates must be positive")
    allowed = [n for n in names if n.casefold() != drug["drug_name"].casefold()]
    if not allowed:
        return {"reasoning": "", "selected_drugs": []}
    info = (f"Target Drug: {drug['drug_name']} | Cell Type: {drug['cell_type']}\n"
            f"Canonical SMILES: {drug['smiles']}\n"
            f"Allowed candidates: {json.dumps(allowed, ensure_ascii=False)}")
    template = template.replace("at most 3 candidate", f"at most {limit} candidate")
    template = template.replace("one and 3 candidates", f"one and {limit} candidates")
    prompt = template.rstrip() + "\n\n" + info
    verifier = REPO_ROOT / "prompts/two_stage/verification.txt"

    def request(message, pair=None):
        for attempt in range(5):
            reply = call(message)
            try:
                scores, reason = _parse(reply, drug, allowed, limit, pair)
                return reply, scores, reason
            except ValueError:
                if attempt == 4:
                    raise

    first, a, reasoning = request(prompt)
    second, b, _ = request(prompt)
    check = (verifier.read_text(encoding="utf-8").rstrip() + "\n\n" + info
             + "\nRetrieval Result A:\n" + first + "\nRetrieval Result B:\n" + second)
    _, consistency, _ = request(check, (a, b))
    scores = {name: confidence * consistency[name] for name, confidence in a.items()}
    return {
        "reasoning": reasoning,
        "selected_drugs": [
            {"drug_name": name, "score": scores[name]}
            for name in sorted(scores, key=scores.get, reverse=True) if scores[name] > 0
        ],
    }
