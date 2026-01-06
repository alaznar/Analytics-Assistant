import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from src.prompts import SYSTEM_PROMPT, USER_TEMPLATE

load_dotenv()


@dataclass
class LLMOutput:
    plan: str
    code: str
    explanation: str


def _coerce_json(text: str) -> dict:
    """
    Intenta parsear JSON. Si el modelo devuelve basura alrededor,
    intenta recortar a primer { ... }.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        # try to extract first json object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def ask_llm_for_pandas(
    question: str,
    dataset_profile_json: str,
    model: str = "gpt-4o-mini",
    allow_plot: bool = True,
    want_df_result: bool = True,
) -> LLMOutput:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Falta OPENAI_API_KEY en el entorno (usa .env o Streamlit Secrets).")

    client = OpenAI(api_key=api_key)

    user_msg = USER_TEMPLATE.format(
        dataset_profile=dataset_profile_json,
        question=question,
        allow_plot=str(allow_plot).lower(),
        want_df_result=str(want_df_result).lower(),
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )

    content = resp.choices[0].message.content or ""
    data = _coerce_json(content)

    plan = str(data.get("plan", "")).strip()
    code = str(data.get("code", "")).strip()
    explanation = str(data.get("explanation", "")).strip()

    if not code:
        raise RuntimeError("El modelo no devolvió código. Intenta reformular la pregunta.")

    # Asegurar convención: `result`
    if "result" not in code:
        code += "\n\nresult = None  # fallback\n"

    return LLMOutput(plan=plan, code=code, explanation=explanation)
