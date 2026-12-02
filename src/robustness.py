"""Defensive HTML/text normalization and evasion-robustness benchmark suite."""

from __future__ import annotations

import html
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, Comment, Tag
from joblib import parallel_backend
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, SEED, TABLES_DIR  # noqa: E402
from src.models import build_model_pipeline  # noqa: E402
from src.preprocess import extract_raw_metadata_row, normalize_email_text  # noqa: E402

_LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)

_SPACED_LETTERS_RE = re.compile(r"(?<![a-zA-Z])(?:[a-zA-Z0-9][\s._\-*]){2,}[a-zA-Z0-9](?![a-zA-Z])")
_INLINE_SEP_RE = re.compile(r"\b([a-zA-Z]{1,2})[._\-*]+([a-zA-Z]{1,2})(?:[._\-*]+([a-zA-Z]{1,2}))+\b")

_SYNONYM_EVASION_MAP: dict[str, str] = {
    "free": "complimentary",
    "buy": "purchase",
    "money": "funds",
    "cash": "currency",
    "click": "visit",
    "urgent": "immediate",
    "winner": "recipient",
    "offer": "promotion",
    "password": "credentials",
    "verify": "confirm",
}


@dataclass
class DefensiveSanitizationResult:
    """Output of the defensive HTML & obfuscation sanitization pipeline."""

    clean_visible_text: str
    normalized_tokens_text: str
    hidden_text_detected: bool
    hidden_fragments_count: int
    hidden_chars_removed: int
    obfuscation_flags: list[str]


def _parse_css_props(style_str: str) -> dict[str, str]:
    props: dict[str, str] = {}
    for decl in style_str.split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            props[k.strip().lower()] = v.strip().lower()
    return props


def _is_white_color(val: str) -> bool:
    v = val.replace(" ", "").lower()
    return v in {"white", "#fff", "#ffffff", "rgb(255,255,255)", "rgba(255,255,255,1)"}


def _is_tiny_font(val: str) -> bool:
    m = re.match(r"([0-9]+(?:\.[0-9]+)?)\s*(px|pt|em|rem)?", val.strip().lower())
    if not m:
        return False
    size = float(m.group(1))
    unit = m.group(2) or "px"
    if unit in {"px", "pt"}:
        return size <= 3.0
    return size <= 0.25


def _is_hidden_tag(tag: Tag) -> bool:
    style = tag.attrs.get("style", "") if isinstance(tag.attrs, dict) else ""
    if style:
        props = _parse_css_props(str(style))
        if props.get("display") == "none" or props.get("visibility") == "hidden":
            return True
        if props.get("opacity") in {"0", "0.0"}:
            return True
        color = props.get("color", "")
        bg = props.get("background-color", "") or props.get("background", "")
        if color and (_is_white_color(color) or (bg and color == bg)):
            return True
        if "font-size" in props and _is_tiny_font(props["font-size"]):
            return True

    if tag.name and tag.name.lower() == "font":
        col = str(tag.attrs.get("color", "")).lower()
        sz = str(tag.attrs.get("size", "")).strip()
        if col and _is_white_color(col):
            return True
        if sz in {"0", "1"}:
            return True
    return False


def strip_hidden_html(raw_input: str) -> tuple[str, int, int]:
    """Parse HTML via BeautifulSoup, remove hidden/salted nodes, and return visible text."""
    if not ("<" in raw_input and ">" in raw_input):
        return raw_input, 0, 0

    soup = BeautifulSoup(raw_input, "lxml")
    hidden_count = 0
    hidden_chars = 0

    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        hidden_count += 1
        hidden_chars += len(str(comment))
        comment.extract()

    for tag_name in ("script", "style", "noscript"):
        for node in soup.find_all(tag_name):
            node.decompose()

    # Detect and strip hidden-text salting nodes
    for node in list(soup.find_all(True)):
        if getattr(node, "attrs", None) is None:
            continue
        if _is_hidden_tag(node):
            text_len = len(node.get_text(" ", strip=True))
            if text_len > 0:
                hidden_count += 1
                hidden_chars += text_len
            node.decompose()

    # Unwrap non-standard/custom tags without inserting spaces that split words
    standard_block_tags = {"p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "body", "html"}
    for node in list(soup.find_all(True)):
        if node.name and node.name.lower() not in standard_block_tags and node.name.lower() not in {
            "a", "span", "b", "strong", "i", "em", "u", "font", "table", "tbody", "thead"
        }:
            node.unwrap()

    visible = soup.get_text(separator=" ", strip=True)
    return visible, hidden_count, hidden_chars


def normalize_obfuscated_text(text: str) -> tuple[str, list[str]]:
    """Defensively normalize HTML entities, diacritics, spaced letters, and leetspeak."""
    flags: list[str] = []
    unescaped = html.unescape(text)
    if unescaped != text:
        flags.append("html_entities_decoded")

    # Strip combining diacritical marks (e.g., späm -> spam)
    nfkd = unicodedata.normalize("NFKD", unescaped)
    no_diacritics = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    if no_diacritics != unescaped:
        flags.append("diacritics_normalized")

    # Collapse obfuscated character spacing (e.g., "F-r-e-e" or "s p a m" -> "free", "spam")
    def _collapse_spaced(match: re.Match[str]) -> str:
        flags.append("spaced_obfuscation")
        return re.sub(r"[\s._\-*]+", "", match.group(0))

    despaced = _SPACED_LETTERS_RE.sub(_collapse_spaced, no_diacritics)
    despaced = _INLINE_SEP_RE.sub(lambda m: re.sub(r"[._\-*]+", "", m.group(0)), despaced)

    # Normalize mixed alphanumeric leetspeak tokens (e.g., fr33 -> free, m1e1s1s1a1g1e)
    out_tokens: list[str] = []
    for tok in despaced.split():
        has_alpha = any(c.isalpha() for c in tok)
        has_leet = any(c in "013457@$" for c in tok)
        if has_alpha and has_leet and not tok.lower().startswith("http") and "@" not in tok[1:-1]:
            flags.append("leetspeak_normalized")
            out_tokens.append(tok.translate(_LEET_MAP))
        else:
            out_tokens.append(tok)

    dedup_flags = sorted(set(flags))
    return " ".join(out_tokens), dedup_flags


def defensive_sanitize_email(raw_email: str) -> DefensiveSanitizationResult:
    """Full defensive pipeline: HTML parse -> hidden-text removal -> obfuscation normalization."""
    visible, hidden_cnt, hidden_chars = strip_hidden_html(raw_email)
    deobf, obf_flags = normalize_obfuscated_text(visible)
    if hidden_cnt > 0:
        obf_flags = sorted(set(obf_flags + ["hidden_text_salting"]))
    normalized = normalize_email_text(deobf)
    return DefensiveSanitizationResult(
        clean_visible_text=deobf,
        normalized_tokens_text=normalized,
        hidden_text_detected=hidden_cnt > 0,
        hidden_fragments_count=hidden_cnt,
        hidden_chars_removed=hidden_chars,
        obfuscation_flags=obf_flags,
    )


# --- Defensive Robustness Evaluation Perturbations (Testing Only) ---

def perturb_obfuscation(text: str, rng: np.random.Generator) -> str:
    """Apply character spacing, leetspeak/diacritics, and HTML-entity encoding to spam tokens."""
    words = text.split()
    out: list[str] = []
    leet = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "a_dia": "ä"}
    for idx, w in enumerate(words):
        if len(w) >= 4 and w.isalpha() and idx % 3 == 0:
            if idx % 6 == 0:
                # HTML-entity encode + spacing
                out.append("-".join(f"&#x{ord(c):x};" for c in w))
            else:
                # Leetspeak + diacritic
                conv = "".join(leet.get(c.lower(), c) for c in w)
                out.append(conv.replace("a", "ä", 1))
        else:
            out.append(w)
    return " ".join(out)


def perturb_word_salad(text: str, ham_snippets: Sequence[str], rng: np.random.Generator) -> str:
    """Apply synonym replacement and inject benign ham words."""
    words = [_SYNONYM_EVASION_MAP.get(w.lower(), w) for w in text.split()]
    ham_words = str(ham_snippets[int(rng.integers(0, len(ham_snippets)))]).split()[:25]
    return " ".join(words + ham_words)


def perturb_hidden_text_salting(text: str, ham_snippets: Sequence[str], rng: np.random.Generator) -> str:
    """Wrap spam text alongside hidden-text salting HTML (display:none, white-on-white, 1px)."""
    decoy = str(ham_snippets[int(rng.integers(0, len(ham_snippets)))])[:250]
    return (
        f"<html><body>"
        f"<p>{text}</p>"
        f'<div style="display:none">{decoy}</div>'
        f'<span style="color:white;background-color:white;font-size:1px">{decoy}</span>'
        f"</body></html>"
    )


def perturb_multilingual_mixing(text: str, rng: np.random.Generator) -> str:
    """Mix Spanish/French/German clauses into an email to test multilingual robustness."""
    clauses = [
        "Estimado usuario por favor confirme su cuenta bancaria urgente.",
        "Bonjour veuillez verifier votre message confidentiel maintenant.",
        "Sehr geehrte Damen und Herren bitte prufen Sie das Angebot heute.",
    ]
    chosen = clauses[int(rng.integers(0, len(clauses)))]
    return f"{chosen} {text}"


def _build_eval_df(raw_texts: Sequence[str], labels: np.ndarray, use_defense: bool) -> pd.DataFrame:
    rows = []
    for raw, lbl in zip(raw_texts, labels):
        meta = extract_raw_metadata_row(raw)
        if use_defense:
            clean = defensive_sanitize_email(raw).normalized_tokens_text
        else:
            # Naive normalization without HTML hidden-text stripping or deobfuscation
            clean = normalize_email_text(raw)
        rows.append({"clean_text": clean, "label": int(lbl), **meta})
    return pd.DataFrame(rows)


def evaluate_evasion_robustness(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_names: Sequence[str] = ("NB", "LR", "RF", "SVM", "XGBoost"),
    feature_config: str = "Text+Metadata_Scaled",
    eval_size: int = 1000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Benchmark clean vs. perturbed evaluation sets with and without defensive normalization."""
    rng = np.random.default_rng(seed)
    sub = test_df.sample(n=min(eval_size, len(test_df)), random_state=seed).reset_index(drop=True)
    ham_pool = sub[sub["label"] == 0]["raw_text"].tolist() or ["meeting schedule attached review"]

    # Fit classifiers on clean training corpus
    fitted_pipes: dict[str, Any] = {}
    y_train = train_df["label"].to_numpy(dtype=int)
    with parallel_backend("threading", n_jobs=8):
        for m_name in model_names:
            pipe = build_model_pipeline(m_name, feature_config, seed=seed)
            pipe.fit(train_df, y_train)
            fitted_pipes[m_name] = pipe

    y_test = sub["label"].to_numpy(dtype=int)
    raw_test = sub["raw_text"].tolist()

    # Build perturbation sets (perturb spam emails; leave ham emails unmodified)
    attack_builders = {
        "clean": lambda t: t,
        "obfuscation": lambda t: perturb_obfuscation(t, rng),
        "word_salad": lambda t: perturb_word_salad(t, ham_pool, rng),
        "hidden_text_salting": lambda t: perturb_hidden_text_salting(t, ham_pool, rng),
        "multilingual_mixing": lambda t: perturb_multilingual_mixing(t, rng),
    }

    rows: list[dict[str, Any]] = []
    for attack_name, fn in attack_builders.items():
        perturbed_raw = [fn(t) if lbl == 1 else t for t, lbl in zip(raw_test, y_test)]
        for use_defense in (False, True):
            eval_df = _build_eval_df(perturbed_raw, y_test, use_defense=use_defense)
            for m_name, pipe in fitted_pipes.items():
                preds = pipe.predict(eval_df)
                acc = float(accuracy_score(y_test, preds))
                f1 = float(f1_score(y_test, preds, zero_division=0))
                rows.append(
                    {
                        "attack": attack_name,
                        "defensive_normalization": use_defense,
                        "model": m_name,
                        "accuracy": acc,
                        "f1": f1,
                    }
                )

    res_df = pd.DataFrame(rows)
    clean_base = res_df[(res_df["attack"] == "clean") & (~res_df["defensive_normalization"])][
        ["model", "accuracy", "f1"]
    ].rename(columns={"accuracy": "clean_accuracy", "f1": "clean_f1"})
    res_df = res_df.merge(clean_base, on="model", how="left")
    res_df["acc_drop"] = res_df["clean_accuracy"] - res_df["accuracy"]
    res_df["f1_drop"] = res_df["clean_f1"] - res_df["f1"]
    return res_df


def main() -> None:
    a_src = pd.read_parquet(PROCESSED_DATA_DIR / "A_src_27k.parquet")
    a_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "A_tgt_9956.parquet")
    res_df = evaluate_evasion_robustness(train_df=a_src, test_df=a_tgt, eval_size=1000, seed=SEED)
    res_df.to_csv(TABLES_DIR / "robustness_evasion.csv", index=False)
    print("\n=== Defensive Evasion Robustness Results ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
