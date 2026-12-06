"""Shared settings: paths, model registry, the translation prompt and chat-template handling.

Everything that must be identical across models and team members lives here, so translate.py (inference)
and finetune.py (training) build exactly the same model input. Importable without torch/transformers.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# short name -> (Hugging Face repo, pinned revision). Pinned so a later upstream change (weights, chat
# template) cannot silently change results. Update a revision only deliberately, for everyone.
MODELS = {
    "tower": ("Unbabel/Tower-Plus-2B", "4d779ca939174189c0677d4a75642d36d6a33b66"),
    "gemma": ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"),
    "eurollm": ("utter-project/EuroLLM-1.7B-Instruct", "a25c7fa65fc2a644e6270b8940dbe295b51da681"),
    "apertus": ("swiss-ai/Apertus-v1.1-1.5B-Instruct", "9e9d01154446a645d30f04174cf1515a38058be7"),
    "llama": ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"),
    "qwen": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
}

# Extra variables passed to every chat template (templates ignore variables they do not use):
#   enable_thinking=False  Qwen3 thinks by default (would emit <think> reasoning); Gemma 4's default is already off.
#   date_string            Llama 3.2 otherwise writes *today's* date into its system header, so the prompt
#                          would change from day to day. Fixed to the template's own default date.
CHAT_KWARGS = dict(enable_thinking=False, date_string="26 Jul 2024")

# Official WMT25 en->et instruction (General MT shared task), split around its domain sentence(s).
# "literary", "news", "social" and "speech" are verbatim from WMT25 (prepare_data.py checks this);
# "subtitles" and "general" are ours, in the same style, for the training corpora.
INSTRUCTION_HEAD = (
    "You are a professional English-to-Estonian translator, tasked with providing translations suitable for "
    "use in Estonia (et_EE). Your goal is to accurately convey the meaning and nuances of the original English "
    "text while adhering to Estonian grammar, vocabulary, and cultural sensitivities. "
)
INSTRUCTION_TAIL = (
    " Produce only the Estonian translation, without any additional explanations or commentary. Retain the "
    "paragraph breaks (double new lines) from the input text. Please translate the following English text "
    "into Estonian (et_EE):"
)
DOMAIN = {
    "literary": "The original English text is a short story. Aim to maintain the original tone and register, "
    "retaining the emotional depth of the story. Dialogues should sound natural and follow the conventions of "
    "the target language.",
    "news": "The original English text is a news article. Ensure the translation is formal, objective, and "
    "clear. Maintain a neutral and informative tone consistent with journalistic standards.",
    "social": "The original English text is user-generated content from a social media platform. Ensure you do "
    "not reproduce spelling mistakes, abbreviations or marks of expressivity. Platform-specific elements such "
    "as hashtags or userids should be translated as-is.",
    "speech": "The original English text is automatically transcribed from spoken language. Pay attention to "
    "errors that mimic speech transcription errors and fix as necessary. Maintain the flow and colloquial style "
    "of the speaker in the translation.",
    "subtitles": "The original English text is a line of subtitles from a film or TV series. Dialogues should "
    "sound natural and follow the conventions of the target language.",
    "general": "The original English text is a sentence from a general-domain text. Maintain the original tone "
    "and register.",
}


def instruction(domain: str) -> str:
    return f"{INSTRUCTION_HEAD}{DOMAIN[domain]}{INSTRUCTION_TAIL}"


def user_message(domain: str, src: str) -> str:
    """The user turn for one segment: the WMT25 instruction, a blank line, the English text."""
    return f"{instruction(domain)}\n\n{src}"


def resolve_model(name: str) -> tuple[str, str, str | None]:
    """'qwen' -> ('qwen', 'Qwen/Qwen3-1.7B', revision). Unregistered HF ids are allowed for exploration only."""
    if name in MODELS:
        return (name, *MODELS[name])
    return name.split("/")[-1], name, None


def load_tokenizer(repo: str, revision: str | None, **kw):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo, revision=revision, **kw)
    if tok.pad_token is None:  # Llama 3.2 has no pad token
        tok.pad_token = tok.eos_token
    return tok


def chat_prompt(tok, user: str) -> str:
    """Model input up to the start of the assistant answer (identical at inference and in training)."""
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, **CHAT_KWARGS
    )


def chat_full(tok, user: str, answer: str) -> str:
    """User turn + assistant answer, including the end-of-turn token(s) (training target)."""
    return tok.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": answer}], tokenize=False, **CHAT_KWARGS
    )


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
