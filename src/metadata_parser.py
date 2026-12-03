"""Corpus-derived company/fiscal-year metadata parsing and filtering (#7).

All company names and aliases are derived strictly from the document corpus
(``index/chunk_metadata.jsonl`` and SEC cover pages in ``data/chunks.jsonl``),
never from gold evaluation metadata in ``data/eval_set.jsonl``.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIN_FISCAL_YEAR = 2010
MAX_FISCAL_YEAR = 2029
MAX_YEAR_RANGE_SPAN = 10

_LEGAL_SUFFIX_RE = re.compile(
    r"(?:[\s,]+(?:"
    r"incorporated|inc\.?|corporation|corp\.?|company|co\.?|"
    r"plc\.?|holdings?|international|limited|ltd\.?|l\.?l\.?c\.?|l\.?p\.?|"
    r"n\.?v\.?|s\.?a\.?"
    r"))+\s*$",
    flags=re.IGNORECASE,
)

_LEADING_THE_RE = re.compile(r"^the\s+", flags=re.IGNORECASE)
_REGISTRANT_MARKER_RE = re.compile(r"\(Exact\s+[Nn]ame\s+of\s+[Rr]egistrant")
_TRADING_SYMBOL_MARKER_RE = re.compile(r"Trading\s+Symbol(?:\(s\)|s)?", flags=re.IGNORECASE)
_COVER_TICKER_RE = re.compile(
    r"(?:^|\s)([A-Z]{3,5})\s+"
    r"(?:(?:The\s+)?New\s+York\s+Stock\s+Exchange|NYSE|(?:The\s+)?Nasdaq|NASDAQ)",
    flags=re.MULTILINE,
)
_COMMISSION_PREFIX_RE = re.compile(
    r"^.*?\bCommission\s+[Ff]ile\s+[Nn](?:umber|o\.?)\s*[:.]?\s*[\dA-Za-z\-]+\s*",
    flags=re.IGNORECASE,
)
_DOC_PREFIX_RE = re.compile(r"^([A-Za-z0-9_]+?)_(?:19|20)\d{2}")
_TRAILING_CONJ_RE = re.compile(r"(?:\s*(?:&|\band\b))+\s*$", flags=re.IGNORECASE)

_STOP_ALIASES = frozenset(
    {
        "the",
        "inc",
        "corp",
        "corporation",
        "co",
        "company",
        "plc",
        "holdings",
        "holding",
        "international",
        "group",
        "systems",
        "services",
        "stores",
        "products",
        "america",
        "american",
        "general",
        "united",
        "national",
        "health",
        "resorts",
        "beauty",
        "express",
        "water",
        "works",
        "wholesale",
        "communications",
    }
)

_FOUR_DIGIT_RANGE_RE = re.compile(
    r"(?i)(?:FY\s*'?)?(20[12]\d)\s*(?:-|–|—|\bto\b|\bthrough\b|\bthru\b)\s*(?:FY\s*'?)?(20[12]\d)\b"
)
_TWO_DIGIT_FY_RANGE_RE = re.compile(
    r"(?i)\bFY\s*'?([12]\d)\s*(?:-|–|—|\bto\b|\bthrough\b|\bthru\b)\s*(?:FY\s*'?)?([12]\d)\b"
)
_FOUR_DIGIT_YEAR_RE = re.compile(r"(?i)(?:FY\s*)?\b(20[12]\d)\b")
_FY_FOUR_DIGIT_RE = re.compile(r"(?i)\bFY\s*'?(20[12]\d)\b")
_FY_TWO_DIGIT_RE = re.compile(r"(?i)\bFY\s*'?([12]\d)\b")
_ATTACHED_QUARTER_YEAR_RE = re.compile(
    r"(?i)(?:\bQ[1-4]\s*(20[12]\d)\b|\b(?:FY\s*)?(20[12]\d)Q[1-4]\b)"
)


@dataclass(frozen=True)
class ParserRefinements:
    """Decoupled, toggleable general parser refinements added after Checkpoint 1."""

    enable_cover_tickers: bool = True
    enable_amp_n_initialism: bool = True
    enable_attached_quarter_years: bool = True


BASELINE_PARSER_REFINEMENTS = ParserRefinements(
    enable_cover_tickers=False,
    enable_amp_n_initialism=False,
    enable_attached_quarter_years=False,
)
DEFAULT_PARSER_REFINEMENTS = ParserRefinements()


@dataclass(frozen=True)
class AliasEntry:
    """Compiled company alias matcher."""

    alias: str
    company: str
    case_sensitive: bool
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class AliasCatalog:
    """Corpus-derived alias lookup table with collision diagnostics."""

    entries: list[AliasEntry]
    aliases_by_company: dict[str, list[str]]
    dropped_collisions: dict[str, list[str]]


@dataclass(frozen=True)
class MetadataIndex:
    """Pre-indexed FAISS IDs grouped by (company, fiscal_year) and company."""

    by_company_year: dict[tuple[str, int], list[int]]
    by_company: dict[str, list[int]]
    all_companies: list[str]
    total_chunks: int


@dataclass(frozen=True)
class FilterDecision:
    """Result of applying the 3-tier metadata filter cascade for one question."""

    allowed_faiss_ids: list[int] | None
    tier: str
    parsed_company: str | None
    matched_alias: str | None
    parsed_years: list[int]
    matched_years: list[int]
    pool_size: int


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _extract_registrant_from_cover(text: str) -> str | None:
    """Extract registrant name right above '(Exact name of registrant...' on SEC cover pages."""
    match = _REGISTRANT_MARKER_RE.search(text)
    if not match:
        return None
    before = text[: match.start()]
    lines = [ln.strip(" _\t\r\n\xa0") for ln in before.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return None
    candidate = _normalize_ws(lines[-1])
    candidate = _COMMISSION_PREFIX_RE.sub("", candidate)
    candidate = re.sub(r"^.*?_{3,}\s*", "", candidate)
    candidate = _normalize_ws(candidate).strip(" ._,;:-")
    if 2 <= len(candidate) <= 80:
        return candidate
    return None


def _extract_tickers_from_cover(text: str) -> set[str]:
    """Extract 3-5 letter exchange-listed Trading Symbol(s) from SEC cover pages."""
    match = _TRADING_SYMBOL_MARKER_RE.search(text)
    if not match:
        return set()
    window = text[match.end() : match.end() + 600]
    return {m.group(1) for m in _COVER_TICKER_RE.finditer(window)}


def _load_cover_page_info(
    chunks_path: Path | None,
    include_tickers: bool = True,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Scan only pages 0-1 of data/chunks.jsonl for SEC registrant names & tickers."""
    registrants: dict[str, set[str]] = defaultdict(set)
    tickers: dict[str, set[str]] = defaultdict(set)
    if chunks_path is None or not chunks_path.is_file():
        return registrants, tickers

    cover_pages: dict[tuple[str, str], list[str]] = defaultdict(list)
    with chunks_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("page_number") in (0, 1):
                cover_pages[(record["company"], record["doc_name"])].append(record["text"])

    for (company, _doc_name), texts in cover_pages.items():
        combined = "\n".join(texts)
        reg = _extract_registrant_from_cover(combined)
        if reg:
            registrants[company].add(reg)
        if include_tickers:
            tickers[company].update(_extract_tickers_from_cover(combined))
    return registrants, tickers


def _strip_corporate_wrappers(name: str) -> str:
    """Strip leading 'The ', trailing legal suffixes, and dangling conjunctions."""
    cleaned = _normalize_ws(name).strip(" ,.;:-")
    cleaned = _LEADING_THE_RE.sub("", cleaned)
    prev = None
    while cleaned != prev:
        prev = cleaned
        cleaned = _LEGAL_SUFFIX_RE.sub("", cleaned).strip(" ,.;:-")
        cleaned = _TRAILING_CONJ_RE.sub("", cleaned).strip(" ,.;:-")
    return cleaned


def _split_camel_case(name: str) -> str:
    """Split camelCase or acronym-word boundaries (e.g., 'JPMorgan' -> 'JP Morgan')."""
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return _normalize_ws(s)


def _is_short_case_sensitive_alias(alias: str) -> bool:
    """Short acronyms/tickers (len<=4) require exact case; normal words like 'Nike' do not."""
    if len(alias) > 4:
        return False
    upper_count = sum(1 for ch in alias if ch.isupper())
    if upper_count >= 2:
        return True
    if upper_count >= 1 and any(ch in "&0123456789" for ch in alias):
        return True
    return False


def _generate_company_variants(
    base_names: set[str],
    canonical: str,
    enable_amp_n_initialism: bool = True,
) -> set[str]:
    """Generate simple, general surface aliases from corpus-derived company strings."""
    candidates: set[str] = set()

    def _add(val: str) -> None:
        v = _normalize_ws(val).strip(" ,.;:-")
        if v:
            candidates.add(v)

    seeds: set[str] = set()
    for raw in base_names:
        norm = _normalize_ws(raw).strip(" ,.;:-")
        if not norm:
            continue
        seeds.add(norm)
        stripped = _strip_corporate_wrappers(norm)
        if stripped:
            seeds.add(stripped)
            # Strip trailing '.com' for corporate domain names like 'AMAZON.COM'
            if stripped.lower().endswith(".com") and len(stripped) > 4:
                seeds.add(stripped[:-4].strip())

    # Apply general surface normalizations to each seed
    for seed in list(seeds):
        _add(seed)

        # '&' <-> 'and'
        if "&" in seed:
            _add(re.sub(r"\s*&\s*", " and ", seed))
            _add(re.sub(r"\s*&\s*", " & ", seed))
            parts = [p.strip() for p in seed.split("&") if p.strip()]
            if (
                len(parts) == 2
                and parts[0][0].isalpha()
                and parts[1][0].isalpha()
                and parts[1].casefold() not in _STOP_ALIASES
            ):
                _add(f"{parts[0][0].upper()}&{parts[1][0].upper()}")
                if enable_amp_n_initialism:
                    _add(f"{parts[0][0].upper()}n{parts[1][0].upper()}")
        elif re.search(r"\band\b", seed, flags=re.IGNORECASE):
            _add(re.sub(r"\s+\band\b\s+", " & ", seed, flags=re.IGNORECASE))

        # Hyphen <-> space
        if "-" in seed:
            _add(seed.replace("-", " "))

        # CamelCase split (e.g., 'JPMorgan' -> 'JP Morgan', 'PepsiCo' -> 'Pepsi Co' -> 'Pepsi')
        split_val = _split_camel_case(seed)
        if split_val != seed:
            _add(split_val)
            split_stripped = _strip_corporate_wrappers(split_val)
            if split_stripped:
                _add(split_stripped)

    # Leading all-caps acronym token (>= 3 chars) from canonical name only (e.g., 'CVS Health' -> 'CVS')
    canon_tokens = _normalize_ws(canonical).split()
    if len(canon_tokens) >= 2:
        first = canon_tokens[0].strip(".,")
        if len(first) >= 3 and first.isalpha() and first == first.upper():
            _add(first)

    # Always keep the exact canonical name from chunk metadata
    _add(canonical)
    return candidates


def _is_valid_alias(alias: str) -> bool:
    """Reject empty, stopword-like, numeric-only, or ambiguous 2-letter alphabetic aliases."""
    if len(alias) < 2:
        return False
    if alias.isdigit():
        return False
    if len(alias) == 2 and alias.isalpha():
        return False
    if alias.casefold() in _STOP_ALIASES:
        return False
    # Reject single-letter-fragment PDF spacing artifacts like 'MGM R ESORTS I NTERNATIONAL'
    tokens = alias.split()
    if len(tokens) >= 3 and sum(1 for t in tokens if len(t) == 1 and t.isalpha()) >= 2:
        return False
    return True


def _compile_alias_pattern(alias: str, case_sensitive: bool) -> re.Pattern[str]:
    """Compile word-bounded regex allowing flexible internal whitespace."""
    tokens = alias.split()
    body = r"\s+".join(re.escape(tok) for tok in tokens)
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<!\w){body}(?!\w)", flags=flags)


def build_company_alias_catalog(
    metadata: list[dict[str, Any]],
    chunks_path: Path | None = None,
    refinements: ParserRefinements = DEFAULT_PARSER_REFINEMENTS,
) -> AliasCatalog:
    """Build a collision-free company alias catalog strictly from corpus files."""
    base_names_by_company: dict[str, set[str]] = defaultdict(set)
    for row in metadata:
        company = row["company"]
        base_names_by_company[company].add(company)
        doc_name = row.get("doc_name", "")
        m = _DOC_PREFIX_RE.match(doc_name)
        if m:
            prefix = m.group(1).replace("_", " ").strip()
            # Keep short acronym prefixes (e.g., AES, AMD, 3M) and multi-word underscore prefixes
            if prefix and (" " in prefix or len(prefix) <= 6):
                base_names_by_company[company].add(prefix)

    cover_registrants, cover_tickers = _load_cover_page_info(
        chunks_path, include_tickers=refinements.enable_cover_tickers
    )
    for company, regs in cover_registrants.items():
        if company in base_names_by_company:
            base_names_by_company[company].update(regs)
    for company, tks in cover_tickers.items():
        if company in base_names_by_company:
            base_names_by_company[company].update(tks)

    # Generate candidate aliases per company and detect cross-company collisions case-insensitively
    key_to_companies: dict[str, set[str]] = defaultdict(set)
    variants_by_company_key: dict[tuple[str, str], set[str]] = defaultdict(set)

    for company, bases in base_names_by_company.items():
        variants = _generate_company_variants(
            bases,
            canonical=company,
            enable_amp_n_initialism=refinements.enable_amp_n_initialism,
        )
        for alias in variants:
            if not _is_valid_alias(alias):
                continue
            key = alias.casefold()
            key_to_companies[key].add(company)
            variants_by_company_key[(company, key)].add(alias)

    dropped_collisions: dict[str, list[str]] = {}
    entries: list[AliasEntry] = []
    aliases_by_company: dict[str, list[str]] = {c: [] for c in sorted(base_names_by_company)}

    for key, companies in sorted(key_to_companies.items()):
        if len(companies) > 1:
            dropped_collisions[key] = sorted(companies)
            continue
        company = next(iter(companies))
        forms = sorted(variants_by_company_key[(company, key)])

        # Keep distinct case-sensitive short forms (e.g., both 'JNJ' and 'JnJ') for the same company
        cs_forms = [a for a in forms if _is_short_case_sensitive_alias(a)]
        ci_forms = [a for a in forms if not _is_short_case_sensitive_alias(a)]

        if ci_forms:
            # Prefer a mixed-case representation over ALL-CAPS for case-insensitive aliases
            display = next((a for a in ci_forms if a != a.upper()), ci_forms[0])
            entries.append(
                AliasEntry(
                    alias=display,
                    company=company,
                    case_sensitive=False,
                    pattern=_compile_alias_pattern(display, case_sensitive=False),
                )
            )
            aliases_by_company[company].append(display)
        else:
            for alias in cs_forms:
                entries.append(
                    AliasEntry(
                        alias=alias,
                        company=company,
                        case_sensitive=True,
                        pattern=_compile_alias_pattern(alias, case_sensitive=True),
                    )
                )
                aliases_by_company[company].append(alias)

    # Longest-match-wins ordering (deterministic tie-break)
    entries.sort(key=lambda e: (-len(e.alias), e.alias.casefold(), e.alias, e.company))
    for company in aliases_by_company:
        aliases_by_company[company].sort(key=lambda a: (-len(a), a.casefold(), a))

    return AliasCatalog(
        entries=entries,
        aliases_by_company=aliases_by_company,
        dropped_collisions=dropped_collisions,
    )


def parse_company(question: str, catalog: AliasCatalog) -> tuple[str | None, str | None]:
    """Extract canonical company name from question text using longest-match-wins."""
    best: tuple[int, int, str, str] | None = None  # (-match_len, start_pos, company, alias)
    for entry in catalog.entries:
        m = entry.pattern.search(question)
        if m is None:
            continue
        match_len = m.end() - m.start()
        candidate = (-match_len, m.start(), entry.company, entry.alias)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return None, None
    return best[2], best[3]


def parse_fiscal_years(
    question: str,
    allow_attached_quarter: bool = True,
) -> list[int]:
    """Extract all mentioned fiscal years and expand explicit year ranges."""
    years: set[int] = set()

    for m in _FOUR_DIGIT_RANGE_RE.finditer(question):
        start_y, end_y = int(m.group(1)), int(m.group(2))
        if start_y <= end_y and (end_y - start_y) <= MAX_YEAR_RANGE_SPAN:
            for y in range(start_y, end_y + 1):
                if MIN_FISCAL_YEAR <= y <= MAX_FISCAL_YEAR:
                    years.add(y)

    for m in _TWO_DIGIT_FY_RANGE_RE.finditer(question):
        start_y, end_y = 2000 + int(m.group(1)), 2000 + int(m.group(2))
        if start_y <= end_y and (end_y - start_y) <= MAX_YEAR_RANGE_SPAN:
            for y in range(start_y, end_y + 1):
                if MIN_FISCAL_YEAR <= y <= MAX_FISCAL_YEAR:
                    years.add(y)

    for m in _FOUR_DIGIT_YEAR_RE.finditer(question):
        y = int(m.group(1))
        if MIN_FISCAL_YEAR <= y <= MAX_FISCAL_YEAR:
            years.add(y)

    for m in _FY_FOUR_DIGIT_RE.finditer(question):
        y = int(m.group(1))
        if MIN_FISCAL_YEAR <= y <= MAX_FISCAL_YEAR:
            years.add(y)

    for m in _FY_TWO_DIGIT_RE.finditer(question):
        y = 2000 + int(m.group(1))
        if MIN_FISCAL_YEAR <= y <= MAX_FISCAL_YEAR:
            years.add(y)

    if allow_attached_quarter:
        for m in _ATTACHED_QUARTER_YEAR_RE.finditer(question):
            raw_year = m.group(1) or m.group(2)
            if raw_year:
                y = int(raw_year)
                if MIN_FISCAL_YEAR <= y <= MAX_FISCAL_YEAR:
                    years.add(y)

    return sorted(years)


def build_faiss_lookup(metadata: list[dict[str, Any]]) -> MetadataIndex:
    """Pre-index FAISS row IDs by (company, fiscal_year) and by company."""
    by_company_year: dict[tuple[str, int], list[int]] = defaultdict(list)
    by_company: dict[str, list[int]] = defaultdict(list)

    for row in metadata:
        fid = int(row["faiss_id"])
        company = row["company"]
        fiscal_year = int(row["fiscal_year"])
        by_company_year[(company, fiscal_year)].append(fid)
        by_company[company].append(fid)

    return MetadataIndex(
        by_company_year=dict(by_company_year),
        by_company=dict(by_company),
        all_companies=sorted(by_company.keys()),
        total_chunks=len(metadata),
    )


def select_candidate_faiss_ids(
    parsed_company: str | None,
    parsed_years: list[int],
    md_index: MetadataIndex,
    matched_alias: str | None = None,
    min_candidates: int = 5,
) -> FilterDecision:
    """Apply the 3-tier fallback cascade: (company, years) -> company_only -> unfiltered."""
    if parsed_company is not None and parsed_company in md_index.by_company:
        if parsed_years:
            matched_years: list[int] = []
            union_ids: list[int] = []
            for y in parsed_years:
                ids = md_index.by_company_year.get((parsed_company, y))
                if ids:
                    matched_years.append(y)
                    union_ids.extend(ids)
            if len(union_ids) >= min_candidates:
                return FilterDecision(
                    allowed_faiss_ids=union_ids,
                    tier="company_and_year",
                    parsed_company=parsed_company,
                    matched_alias=matched_alias,
                    parsed_years=list(parsed_years),
                    matched_years=matched_years,
                    pool_size=len(union_ids),
                )

        company_ids = md_index.by_company[parsed_company]
        if len(company_ids) >= min_candidates:
            return FilterDecision(
                allowed_faiss_ids=company_ids,
                tier="company_only",
                parsed_company=parsed_company,
                matched_alias=matched_alias,
                parsed_years=list(parsed_years),
                matched_years=[],
                pool_size=len(company_ids),
            )

    return FilterDecision(
        allowed_faiss_ids=None,
        tier="unfiltered",
        parsed_company=parsed_company,
        matched_alias=matched_alias,
        parsed_years=list(parsed_years),
        matched_years=[],
        pool_size=md_index.total_chunks,
    )
