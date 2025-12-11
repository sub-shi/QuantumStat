import json
from alpha_dsl.dsl import Alpha
from dotenv import load_dotenv
load_dotenv()

# SUPER SHORT SYSTEM MESSAGE (token optimized)
GEN_SYSTEM_PROMPT = (
    "You generate stock alphas in DSL. "
    "Return ONLY compact JSON. No text. No explanation."
)

def make_alpha_generation_prompt(fields, operators_docs, constraints):
    """
    Compressed user prompt to reduce token usage dramatically.
    """
    return (
        f"F={fields} "                 # few tokens
        f"O={operators_docs} "         # short operator names
        f"C={constraints}. "           # short constraints
        "Generate EXACTLY 3 alphas. "  # limit count -> cheaper
        "Format: "
        '[{"n":"a1","e":"expr"}, {"n":"a2","e":"expr"}, {"n":"a3","e":"expr"}]'
    )

def generate_alphas(llm_client, fields, operators_docs, constraints):
    messages = [
        {"role": "system", "content": GEN_SYSTEM_PROMPT},
        {"role": "user", "content": make_alpha_generation_prompt(fields, operators_docs, constraints)}
    ]

    raw = llm_client.chat(messages)

    # ---------- JSON STRIPPER (robust) ----------
    try:
        clean = raw.strip()

        # Remove ``` or ```json wrappers
        if clean.startswith("```"):
            clean = clean.strip("`")
            clean = clean.replace("json", "", 1).strip()

        # Remove "json" prefix if exists
        if clean.lower().startswith("json"):
            clean = clean[4:].strip()

        # Remove trailing or leading garbage
        first_bracket = clean.find("[")
        last_bracket = clean.rfind("]")
        clean = clean[first_bracket:last_bracket+1]

        ideas = json.loads(clean)

    except Exception as e:
        raise ValueError(
            f"Gemini did not return valid JSON.\n"
            f"RAW:\n{raw}\n"
            f"CLEANED:\n{clean}\n"
            f"ERROR: {e}"
        )

    # ---------- MINIMAL RETURN ----------
    return [
        Alpha(name=i["n"], expr=i["e"])
        for i in ideas
    ]
