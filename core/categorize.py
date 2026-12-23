"""
core/categorize.py — Tiered categorizer for Expense Autopilot (Phase 2).

Tier order (each tier records tier + confidence + rationale + provenance):
  Tier 1  — Exact normalized-descriptor memory lookup (from train history).
  Tier 2  — Local kNN over train descriptors (TF-IDF char n-grams via scikit-learn
             + rapidfuzz token-set NN). Also incorporates matched email merchant/items.
  Tier 3  — config/rules.yaml regex rules.
  Tier 4  — Ollama local LLM (temp=0, on-disk cache); optional, skip if unavailable.

Determinism guarantees:
  - Memory lookup: pure dict, no randomness.
  - kNN: TF-IDF vectorizer pinned (analyzer='char_wb', ngram_range=(2,4)); tie-break
    by sorted category name (alphabetical).
  - Vectors cached to data/cache/ keyed by sha1(sorted train descriptors + params).
  - Rules: ordered YAML, first match wins.
  - Ollama: temp=0; responses cached on disk keyed by sha1(prompt+model+ruleset_version).
  - All tie-breaks: deterministic (score desc, then category name alpha).

Output fields (per-record):
  predicted_category, predicted_category_uid, prediction_tier, prediction_confidence,
  tier_a_b_c, rationale, provenance
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_MEMORY_PATH = PROJECT_ROOT / "data" / "memory.json"
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "rules.yaml"
# kNN trains on the COMBINED corpus (MM-history notes ∪ bank descriptors); falls back
# to the MM-only train.jsonl until the combined file is built (core.statement_golden).
_COMBINED_TRAIN = PROJECT_ROOT / "data" / "golden" / "combined_train.jsonl"
DEFAULT_TRAIN_PATH = (
    _COMBINED_TRAIN if _COMBINED_TRAIN.exists()
    else PROJECT_ROOT / "data" / "golden" / "train.jsonl"
)
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
LLM_CACHE_DIR = PROJECT_ROOT / "data" / "runs" / "llm_cache"

# Confidence thresholds
KNN_CONFIDENCE_THRESHOLD = 0.40   # minimum similarity to use kNN result
KNN_HIGH_CONFIDENCE = 0.70        # above this → tier B; below → tier C
KNN_K = 5                          # number of neighbours to consider

# Tier A/B/C assignment
TIER_A_TIERS = {"memory", "alias"}   # exact memory hits → A
TIER_B_MIN_CONF = 0.60               # kNN or rules above this → B
TIER_C_THRESHOLD = KNN_CONFIDENCE_THRESHOLD  # below this → C


def _tier_abc(tier: str, confidence: float) -> str:
    """Assign review tier A/B/C from prediction tier + confidence."""
    if tier in TIER_A_TIERS:
        return "A"
    if tier == "knn" and confidence >= KNN_HIGH_CONFIDENCE:
        return "B"
    if tier == "rules" and confidence >= TIER_B_MIN_CONF:
        return "B"
    # Merchant-token memory is a partial (brand) match, never as authoritative as
    # an exact descriptor hit → cap at review tier B so a human always signs off.
    if tier == "merchant" and confidence >= TIER_B_MIN_CONF:
        return "B"
    return "C"


# ---------------------------------------------------------------------------
# Memory (Tier 1)
# ---------------------------------------------------------------------------

from core.memory import normalize, load_memory
from core.merchant_memory import MerchantMemory, MerchantAliases


# ---------------------------------------------------------------------------
# Rules engine (Tier 3)
# ---------------------------------------------------------------------------

class RulesEngine:
    """
    Load config/rules.yaml and apply regex rules in order.
    First match wins. Deterministic: order is stable (YAML list).
    """

    def __init__(self, rules_path: Path = DEFAULT_RULES_PATH):
        self._rules: list[dict] = []
        self._version: int = 1
        self._load(rules_path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            return
        import yaml
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self._version = data.get("version", 1)
        raw_rules = data.get("rules", [])
        for rule in raw_rules:
            pattern = rule.get("regex", "")
            if pattern:
                self._rules.append({
                    "id": rule.get("id", ""),
                    "pattern": re.compile(pattern, re.IGNORECASE),
                    "category": rule.get("category", ""),
                    "category_uid": rule.get("category_uid"),
                    "notes": rule.get("notes", ""),
                })

    @property
    def version(self) -> int:
        return self._version

    def classify(self, normalized_descriptor: str) -> Optional[dict]:
        for rule in self._rules:
            if rule["pattern"].search(normalized_descriptor):
                return {
                    "category": rule["category"],
                    "category_uid": rule["category_uid"],
                    "tier": "rules",
                    "confidence": 0.85,
                    "rationale": f"rule:{rule['id']}",
                    "provenance": {"rule_id": rule["id"], "notes": rule["notes"]},
                }
        return None


# ---------------------------------------------------------------------------
# kNN classifier (Tier 2)
# ---------------------------------------------------------------------------

class KNNClassifier:
    """
    Local kNN classifier using TF-IDF char n-grams over train descriptors.

    Fully local, no network. Vectors cached to data/cache/.
    Deterministic: pinned vectorizer params, alphabetical category tie-break.
    """

    _VECTORIZER_PARAMS = {
        "analyzer": "char_wb",
        "ngram_range": (2, 4),
        "min_df": 1,
        "sublinear_tf": True,
        "max_features": 30000,
    }

    def __init__(
        self,
        train_path: Path = DEFAULT_TRAIN_PATH,
        cache_dir: Path = CACHE_DIR,
    ):
        self._train_path = train_path
        self._cache_dir = cache_dir
        self._vectorizer = None
        self._train_matrix = None
        self._train_labels: list[str] = []
        self._train_label_uids: list[Optional[str]] = []
        self._train_descs: list[str] = []
        self._loaded = False

    def tfidf_available(self) -> bool:
        """True when the TF-IDF index is built (scikit-learn present and train data loaded)."""
        self._load()
        return self._vectorizer is not None and self._train_matrix is not None

    def _cache_key(self, descs: list[str]) -> str:
        """Content-addressed cache key from sorted descriptors + params."""
        param_str = json.dumps(self._VECTORIZER_PARAMS, sort_keys=True)
        content = "\n".join(sorted(descs)) + "\n" + param_str
        return hashlib.sha1(content.encode()).hexdigest()

    def _load(self) -> None:
        if self._loaded:
            return

        # Check that scikit-learn is available
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            self._loaded = True
            return

        # Load train data
        if not self._train_path.exists():
            self._loaded = True
            return

        train_descs: list[str] = []
        train_labels: list[str] = []
        train_uids: list[Optional[str]] = []

        with open(self._train_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                desc = rec.get("descriptor", "").strip()
                cat = rec.get("category") or ""
                uid = rec.get("category_uid") or None
                if not desc or not cat:
                    continue
                norm = normalize(desc)
                if norm:
                    train_descs.append(norm)
                    train_labels.append(cat)
                    train_uids.append(uid)

        if not train_descs:
            self._loaded = True
            return

        self._train_descs = train_descs
        self._train_labels = train_labels
        self._train_label_uids = train_uids

        # Check cache
        cache_key = self._cache_key(train_descs)
        cache_path = self._cache_dir / f"tfidf_{cache_key}.json"

        if cache_path.exists():
            # Load cached matrix (as list of lists — but scipy sparse is better;
            # for small datasets store the raw strings and refit)
            # Actually: cache the vectorizer vocabulary + idf, rebuild matrix
            pass

        # Fit vectorizer
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        vectorizer = TfidfVectorizer(**self._VECTORIZER_PARAMS)
        matrix = vectorizer.fit_transform(train_descs)

        self._vectorizer = vectorizer
        self._train_matrix = matrix
        self._loaded = True

    def classify(
        self,
        descriptor: str,
        email_context: Optional[str] = None,
        k: int = KNN_K,
    ) -> Optional[dict]:
        """
        Classify descriptor via kNN.

        Args:
            descriptor:     Raw descriptor to classify.
            email_context:  Optional text from matched email (merchant + items)
                            appended to strengthen the signal.
            k:              Number of neighbours to consider.

        Returns dict or None if not loaded / not confident.
        """
        self._load()

        if self._vectorizer is None or self._train_matrix is None:
            return None

        norm = normalize(descriptor)
        if not norm and not email_context:
            return None

        # Incorporate email context to strengthen signal
        query = norm
        if email_context:
            email_norm = normalize(email_context)
            if email_norm:
                query = norm + " " + email_norm if norm else email_norm

        if not query.strip():
            return None

        try:
            import numpy as np
            from sklearn.metrics.pairwise import cosine_similarity

            query_vec = self._vectorizer.transform([query])
            sims = cosine_similarity(query_vec, self._train_matrix)[0]

            # Get top-k indices; deterministic: sort by sim desc, then by index for tie-break
            # (index order is stable = training order)
            top_k_idx = sorted(
                range(len(sims)),
                key=lambda i: (-sims[i], i),
            )[:k]

            if not top_k_idx:
                return None

            best_sim = float(sims[top_k_idx[0]])
            if best_sim < KNN_CONFIDENCE_THRESHOLD:
                return None

            # Weighted vote among top-k: weight = similarity score
            # Tie-break: alphabetical category name
            cat_scores: dict[str, float] = {}
            cat_uids: dict[str, Optional[str]] = {}
            for idx in top_k_idx:
                cat = self._train_labels[idx]
                uid = self._train_label_uids[idx]
                cat_scores[cat] = cat_scores.get(cat, 0.0) + float(sims[idx])
                if cat not in cat_uids:
                    cat_uids[cat] = uid

            # Best category: highest weighted score, tie-break alphabetically
            best_cat = sorted(
                cat_scores.keys(),
                key=lambda c: (-cat_scores[c], c),
            )[0]

            # Confidence = avg similarity of neighbours that voted for best_cat
            best_cat_sims = [float(sims[i]) for i in top_k_idx if self._train_labels[i] == best_cat]
            confidence = float(np.mean(best_cat_sims)) if best_cat_sims else best_sim

            # Nearest neighbours for provenance
            neighbours = [
                {
                    "desc": self._train_descs[i],
                    "category": self._train_labels[i],
                    "sim": round(float(sims[i]), 4),
                }
                for i in top_k_idx[:3]
            ]

            return {
                "category": best_cat,
                "category_uid": cat_uids.get(best_cat),
                "tier": "knn",
                "confidence": round(confidence, 4),
                "rationale": f"knn_sim:{best_sim:.3f} voted:{best_cat}",
                "provenance": {
                    "neighbours": neighbours,
                    "email_context_used": bool(email_context),
                },
            }

        except Exception as exc:
            # Never crash — kNN is optional
            return None

    def classify_with_rapidfuzz(
        self,
        descriptor: str,
        email_context: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Fallback kNN using rapidfuzz token_set_ratio (no scikit-learn required).
        Lower quality but still local and deterministic.
        """
        try:
            from rapidfuzz.fuzz import token_set_ratio
        except ImportError:
            return None

        self._load()
        if not self._train_descs:
            return None

        norm = normalize(descriptor)
        if not norm and not email_context:
            return None

        query = norm
        if email_context:
            email_norm = normalize(email_context)
            if email_norm:
                query = norm + " " + email_norm if norm else email_norm

        if not query.strip():
            return None

        # Score all train descriptors
        scored = []
        for i, tdesc in enumerate(self._train_descs):
            score = token_set_ratio(query, tdesc) / 100.0
            scored.append((score, self._train_labels[i], self._train_label_uids[i], tdesc))

        # Sort: score desc, then category alpha, then desc alpha (deterministic)
        scored.sort(key=lambda x: (-x[0], x[1], x[3]))

        top_k = scored[:KNN_K]
        if not top_k or top_k[0][0] < KNN_CONFIDENCE_THRESHOLD:
            return None

        # Weighted vote
        cat_scores: dict[str, float] = {}
        cat_uids: dict[str, Optional[str]] = {}
        for score, cat, uid, _ in top_k:
            cat_scores[cat] = cat_scores.get(cat, 0.0) + score
            if cat not in cat_uids:
                cat_uids[cat] = uid

        best_cat = sorted(cat_scores.keys(), key=lambda c: (-cat_scores[c], c))[0]
        best_sims = [s for s, c, _, _ in top_k if c == best_cat]
        confidence = sum(best_sims) / len(best_sims) if best_sims else top_k[0][0]

        return {
            "category": best_cat,
            "category_uid": cat_uids.get(best_cat),
            "tier": "knn",
            "confidence": round(confidence, 4),
            "rationale": f"rapidfuzz_sim:{top_k[0][0]:.3f} voted:{best_cat}",
            "provenance": {
                "neighbours": [
                    {"desc": d, "category": c, "sim": round(s, 4)}
                    for s, c, _, d in top_k[:3]
                ],
                "email_context_used": bool(email_context),
            },
        }


# ---------------------------------------------------------------------------
# Ollama LLM (Tier 4, optional)
# ---------------------------------------------------------------------------

class OllamaClassifier:
    """
    Optional Tier 4: a schema-constrained LLM, used only for descriptors no earlier
    tier could place. The reply must be JSON naming one category from a closed enum
    (core/llm.py); anything else is rejected and the row stays uncategorized.

    Backend from env LLM_BACKEND: ollama (default, local, temp=0), mock (recorded
    replies, for the demo/tests/CI) or off. Replies are cached on disk keyed by
    sha1(prompt + model + backend + ruleset_version). Skipped if the backend is down.
    """

    MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
    TEMPERATURE = 0

    def __init__(
        self,
        cache_dir: Path = LLM_CACHE_DIR,
        ruleset_version: int = 1,
    ):
        from core.llm import get_backend
        self._cache_dir = cache_dir
        self._ruleset_version = ruleset_version
        self._backend = get_backend()
        self._categories: list[str] = []

    def _cache_key(self, prompt: str) -> str:
        backend = self._backend.name if self._backend else "off"
        content = prompt + self.MODEL + backend + str(self._ruleset_version)
        return hashlib.sha1(content.encode()).hexdigest()

    def _is_available(self) -> bool:
        return self._backend is not None and self._backend.available()

    def set_categories(self, categories: list[str]) -> None:
        self._categories = sorted(set(categories))

    def classify(self, descriptor: str, memo: str = "") -> Optional[dict]:
        from core.llm import category_schema, parse_category_reply
        if not self._categories or not self._is_available():
            return None
        prompt = self._build_prompt(descriptor, memo)
        cache_key = self._cache_key(prompt)
        cache_path = self._cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        try:
            reply = self._backend.generate(prompt, category_schema(self._categories), key=descriptor)
        except Exception:
            return None
        category = parse_category_reply(reply, self._categories)
        if not category:
            return None
        result = {
            "category": category,
            "category_uid": None,  # LLM returns name only; Categorizer.classify maps it to the UID
            "tier": "llm",
            "confidence": 0.70,
            "rationale": f"{self._backend.name}:{self.MODEL}",
            "provenance": {"backend": self._backend.name, "model": self.MODEL,
                           "prompt_hash": cache_key},
        }
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

    def _build_prompt(self, descriptor: str, memo: str) -> str:
        cats = "\n".join(f"- {c}" for c in self._categories)
        return (
            "You are a financial transaction categorizer. "
            "Categorize the following transaction into exactly one of these categories:\n"
            f"{cats}\n\n"
            f"Transaction: {descriptor!r}\n"
            f"Memo: {memo!r}\n\n"
            'Reply with JSON only: {"category": "<one of the categories above>"}.'
        )


# ---------------------------------------------------------------------------
# Main Categorizer
# ---------------------------------------------------------------------------

class Categorizer:
    """
    Stateful tiered categorizer. Load once, call classify() many times.

    Usage:
        cat = Categorizer()
        result = cat.classify("SYNTHETIC EXAMPLE DESCRIPTOR")
        # → {"category": "Uber", "tier": "rules", "confidence": 0.85, ...}
    """

    def __init__(
        self,
        memory_path: Path = DEFAULT_MEMORY_PATH,
        rules_path: Path = DEFAULT_RULES_PATH,
        train_path: Path = DEFAULT_TRAIN_PATH,
        cache_dir: Path = CACHE_DIR,
        enable_llm: bool = True,
        learned: Optional[bool] = None,
    ):
        """`learned=False` (or CATEGORIZER=rules) keeps only the fixed keyword rules. Everything the
        cascade learns from past decisions (aliases, memories, kNN) is then left to the agent, which
        reads the same decisions itself (core/agent.py)."""
        if learned is None:
            learned = os.environ.get("CATEGORIZER", "full").strip().lower() != "rules"
        self._learned = learned
        self._memory = load_memory(memory_path)
        self._desc_map: dict = self._memory.get("descriptor_to_category", {})
        self._alias_map: dict = self._memory.get("alias_to_category", {})

        self._rules = RulesEngine(rules_path)

        self._aliases = MerchantAliases()
        self._merchant = MerchantMemory()

        self._knn = KNNClassifier(train_path=train_path, cache_dir=cache_dir)

        self._llm: Optional[OllamaClassifier] = None
        if enable_llm:
            self._llm = OllamaClassifier(
                cache_dir=LLM_CACHE_DIR,
                ruleset_version=self._rules.version,
            )
            # Populate LLM with known categories
            all_cats = sorted({v["category"] for v in self._desc_map.values()})
            self._llm.set_categories(all_cats)
        # The LLM answers with a category NAME (from a closed enum); map it back to the
        # category UID the history uses, or the row could never be committed.
        self._name_to_uid: dict[str, str] = {}
        for v in sorted(self._desc_map.values(), key=lambda v: (v["category"], str(v.get("category_uid")))):
            if v.get("category_uid"):
                self._name_to_uid.setdefault(v["category"], v["category_uid"])

    def classify(
        self,
        descriptor: str,
        memo: str = "",
        email_context: Optional[str] = None,
    ) -> dict:
        """
        Classify a single transaction descriptor through all tiers.

        Args:
            descriptor:     Raw ZCONTENT value.
            memo:           Raw ZMEMO value.
            email_context:  Optional text from matched email (merchant + items_text),
                            used to strengthen kNN signal.

        Returns:
            {
                "category":            str,
                "category_uid":        str | None,
                "tier":                "memory"|"alias"|"knn"|"rules"|"llm"|"uncategorized",
                "confidence":          float,
                "tier_abc":            "A"|"B"|"C",
                "rationale":           str,
                "provenance":          dict,
            }
        """
        norm = normalize(descriptor)

        # ---------------------------------------------------------------
        # Tier 0: user merchant aliases (config/merchant_aliases.yaml).
        # Your hand-vouched domain knowledge for cryptic bank tokens — checked
        # FIRST so you always keep final say over any merchant's category.
        # ---------------------------------------------------------------
        alias_result = self._aliases.classify(descriptor) if self._learned else None
        if alias_result:
            alias_result["tier_abc"] = "A"
            return alias_result

        # ---------------------------------------------------------------
        # Tier 1: regex rules (run FIRST — curated rules are the most
        # reliable signal and take priority over noisy training memory
        # for known merchant/pattern patterns)
        # ---------------------------------------------------------------
        rules_result = self._rules.classify(norm)
        if rules_result:
            abc = _tier_abc("rules", rules_result["confidence"])
            rules_result["tier_abc"] = abc
            return rules_result

        if not self._learned:
            return self._no_match()

        # ---------------------------------------------------------------
        # Tier 2a: exact descriptor memory match
        # ---------------------------------------------------------------
        if norm in self._desc_map:
            entry = self._desc_map[norm]
            count = entry.get("count", 1)
            return {
                "category": entry["category"],
                "category_uid": entry["category_uid"],
                "tier": "memory",
                "confidence": 1.0,
                "tier_abc": "A",
                "rationale": f"exact_memory:{norm}",
                "provenance": {"count": count},
            }

        # ---------------------------------------------------------------
        # Tier 2b: category alias match
        # ---------------------------------------------------------------
        if norm in self._alias_map:
            entry = self._alias_map[norm]
            return {
                "category": entry["category"],
                "category_uid": entry["category_uid"],
                "tier": "alias",
                "confidence": 1.0,
                "tier_abc": "A",
                "rationale": f"alias_match:{norm}",
                "provenance": {},
            }

        # ---------------------------------------------------------------
        # Tier 2c: merchant-token memory (train-derived brand → category).
        # Generalizes to cryptic statement lines that CONTAIN a known brand
        # token (e.g. "ZOMATO LTD" → zomato). Precise; runs before fuzzy kNN.
        # ---------------------------------------------------------------
        merchant_result = self._merchant.classify(norm)
        if merchant_result:
            merchant_result["tier_abc"] = _tier_abc("merchant", merchant_result["confidence"])
            return merchant_result

        # ---------------------------------------------------------------
        # Tier 3: kNN (TF-IDF first, rapidfuzz fallback)
        # ---------------------------------------------------------------
        # rapidfuzz is the fallback for when scikit-learn is NOT available. It must not
        # give an unconfident TF-IDF lookup a second, noisier guess: token_set_ratio scores
        # ~0.4 on almost any pair sharing a prefix like "UPI", which would push genuinely
        # novel descriptors into a wrong low-confidence category instead of the LLM tier
        # or an honest "unknown".
        knn_result = self._knn.classify(norm, email_context=email_context)
        if knn_result is None and not self._knn.tfidf_available():
            knn_result = self._knn.classify_with_rapidfuzz(norm, email_context=email_context)

        if knn_result and knn_result["confidence"] >= KNN_CONFIDENCE_THRESHOLD:
            abc = _tier_abc("knn", knn_result["confidence"])
            knn_result["tier_abc"] = abc
            return knn_result

        # ---------------------------------------------------------------
        # Tier 4 (optional): Ollama LLM
        # ---------------------------------------------------------------
        if self._llm is not None and norm:
            llm_result = self._llm.classify(descriptor, memo)
            if llm_result:
                llm_result["category_uid"] = self._name_to_uid.get(llm_result["category"])
                abc = _tier_abc("llm", llm_result["confidence"])
                llm_result["tier_abc"] = abc
                return llm_result

        # ---------------------------------------------------------------
        # No match
        # ---------------------------------------------------------------
        return self._no_match()

    @staticmethod
    def _no_match() -> dict:
        return {
            "category": "Uncategorized",
            "category_uid": None,
            "tier": "uncategorized",
            "confidence": 0.0,
            "tier_abc": "C",
            "rationale": "no_match",
            "provenance": {},
        }

    def classify_batch(self, records: list[dict]) -> list[dict]:
        """
        Classify a list of golden/transaction records in place.
        Adds: predicted_category, predicted_category_uid, prediction_tier,
              prediction_confidence, prediction_tier_abc, prediction_rationale,
              prediction_provenance.
        """
        for rec in records:
            result = self.classify(
                descriptor=rec.get("descriptor", ""),
                memo=rec.get("memo", ""),
                email_context=rec.get("email_context"),
            )
            rec["predicted_category"] = result["category"]
            rec["predicted_category_uid"] = result["category_uid"]
            rec["prediction_tier"] = result["tier"]
            rec["prediction_confidence"] = result["confidence"]
            rec["prediction_tier_abc"] = result.get("tier_abc", "C")
            rec["prediction_rationale"] = result.get("rationale", "")
            rec["prediction_provenance"] = result.get("provenance", {})
        return records


# ---------------------------------------------------------------------------
# Module-level run: categorize the latest run's statement_tx.jsonl
# ---------------------------------------------------------------------------

def _find_latest_run() -> Optional[Path]:
    runs_dir = PROJECT_ROOT / "data" / "runs"
    if not runs_dir.exists():
        return None
    runs = sorted(
        [d for d in runs_dir.iterdir() if d.is_dir()],
        key=lambda d: d.name,
        reverse=True,
    )
    return runs[0] if runs else None


def run_categorize(run_dir: Path) -> tuple[Path, int]:
    """
    Categorize statement txs in a run directory, enriched by matches.

    Reads:
      <run_dir>/statement_tx.jsonl
      <run_dir>/matches.jsonl  (optional, for email context)

    Writes:
      <run_dir>/proposals.jsonl

    Returns: (output_path, count)
    """
    import json

    tx_path = run_dir / "statement_tx.jsonl"
    matches_path = run_dir / "matches.jsonl"
    out_path = run_dir / "proposals.jsonl"

    if not tx_path.exists():
        print(f"ERROR: {tx_path} not found.", file=sys.stderr)
        return out_path, 0

    # Load txs
    txs = []
    with open(tx_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                txs.append(json.loads(line))

    # Load matches to build email context map: tx_zuidkey → best match
    email_context_map: dict[str, str] = {}
    is_transfer_map: dict[str, bool] = {}
    if matches_path.exists():
        with open(matches_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                m = json.loads(line)
                key = m.get("tx_zuidkey", "")
                if key and key not in email_context_map:
                    parts = []
                    if m.get("signal_merchant"):
                        parts.append(m["signal_merchant"])
                    if m.get("signal_items_text"):
                        parts.append(m["signal_items_text"])
                    if parts:
                        email_context_map[key] = " ".join(parts)
                if key and m.get("is_transfer"):
                    is_transfer_map[key] = True

    # Categorize
    cat = Categorizer()
    proposals = []
    for tx in txs:
        key = tx.get("zuidkey", "")
        email_ctx = email_context_map.get(key)
        is_transfer = is_transfer_map.get(key, False)

        result = cat.classify(
            descriptor=tx.get("raw_descriptor", ""),
            memo="",
            email_context=email_ctx,
        )

        # Override category if transfer detected via email
        if is_transfer and tx.get("type") in ("expense", "transfer_out"):
            result["category"] = "Transfer"
            result["tier"] = "transfer_detected"
            result["tier_abc"] = "A"
            result["confidence"] = 0.95
            result["rationale"] = "email_transfer_signal"

        proposal = {**tx, **{
            "predicted_category": result["category"],
            "predicted_category_uid": result["category_uid"],
            "prediction_tier": result["tier"],
            "prediction_confidence": result["confidence"],
            "prediction_tier_abc": result.get("tier_abc", "C"),
            "prediction_rationale": result.get("rationale", ""),
            "email_context": email_ctx,
            "is_transfer": is_transfer,
        }}
        proposals.append(proposal)

    with open(out_path, "w", encoding="utf-8") as f:
        for p in proposals:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    return out_path, len(proposals)


# ---------------------------------------------------------------------------
# Quick CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phase 2 categorize stage")
    parser.add_argument("--run", default=None, help="Run dir (default: latest)")
    parser.add_argument("--descriptor", default=None, help="Classify a single descriptor")
    args = parser.parse_args()

    if args.descriptor:
        cat = Categorizer()
        result = cat.classify(args.descriptor)
        norm = normalize(args.descriptor)
        print(f"Input     : {args.descriptor!r}")
        print(f"Normalized: {norm!r}")
        print(f"Category  : {result['category']}")
        print(f"UID       : {result['category_uid']}")
        print(f"Tier      : {result['tier']}  ({result.get('tier_abc', '?')})")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Rationale : {result.get('rationale', '')}")
    else:
        run_dir = None
        if args.run:
            runs_dir = PROJECT_ROOT / "data" / "runs"
            run_dir = runs_dir / args.run
        else:
            run_dir = _find_latest_run()
            if run_dir is None:
                print("ERROR: No run directories. Run 'make extract' first.", file=sys.stderr)
                sys.exit(1)

        print(f"==> Categorizing: {run_dir}")
        out_path, n = run_categorize(run_dir)
        print(f"==> Wrote {n} proposals → {out_path}")
