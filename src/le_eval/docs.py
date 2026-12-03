"""The document collection: cleaning the shared list and mapping retrieved chunks to papers."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import PurePosixPath
from urllib.parse import unquote

import pandas as pd
from rapidfuzz import fuzz, process, utils

from . import config
from .parsing import Chunk, normalise_name

# 28 categories, many with 1-2 papers -> grouped for stratified sampling and reporting.
CATEGORY_GROUPS = {
    "Fundamentals": "Fundamentals",
    "Prompt Engineering/Context Engineering": "Prompt & context engineering",
    "(Design for) Human-AI Interaction": "Human-AI interaction",
    "Retrieval-Augmented Generation": "RAG & retrieval",
    "Building Agents": "Building agents & frameworks",
    "AI Agent Frameworks": "Building agents & frameworks",
    "Self-improvement/Evolution": "Building agents & frameworks",
    "Evaluating Agents": "Evaluating agents",
    "Challenges: Safety and Security": "Safety, security & ethics",
    "Challenges: Other": "Safety, security & ethics",
    "Ethics": "Safety, security & ethics",
    "Emergent Abilities and World Models": "Emergent abilities & world models",
}


def category_group(cat: str) -> str:
    if cat in CATEGORY_GROUPS:
        return CATEGORY_GROUPS[cat]
    if cat.startswith("Applications"):
        return "Applications"
    return "Other"


# Publication years for entries whose URL does not reveal it (non-arXiv). Verify if unsure.
YEAR_OVERRIDES = {
    "Attention Is All You Need": 2017,
    "Guidelines for Human-AI Interaction": 2019,
    "Re-examining Whether, Why, and How Human-AI Interaction Is Uniquely Difficult to Design": 2020,
    "A model for types and levels of human interaction with automation": 2000,
    "Towards Mutual Theory of Mind in Human-AI Interaction: How Language Reflects What Students "
    "Perceive About a Virtual Teaching Assistant": 2021,
    "Artificial intelligence and the future of work: Human-AI symbiosis in organizational "
    "decision making": 2018,
    "The Metacognitive Demands and Opportunities of Generative AI": 2024,
    "Building effective agents": 2024,
    "A practical guide to building agents": 2025,
    "Agent Design Patterns for Assistance Systems in various Domains – a Survey": 2018,
    "Prompt engineering as a new 21st century skill": 2024,
    "Agentless: Demystifying LLM-based Software Engineering Agents": 2025,
    "What Should We Engineer in Prompts? Training Humans in Requirement-Driven LLM Use": 2025,
    # best guesses from venue / DOI numbering - check against the papers if it matters
    "Can AI Expand the Human Mind?": 2025,
    "A qualitative shift in AI capabilities: A “bitter lesson” for human-AI interaction "
    "research?": 2026,
    "Measuring AI agent autonomy in practice": 2026,
    "A warning about ‘model welfare’": 2025,
    "The Value of Prompting Skills": 2026,
    "Sufficient Context: A New Lens on Retrieval Augmented Generation Systems": 2025,
    "Creating General User Models from Computer Use": 2025,
    "Intent-Driven Network Management with Multi-Agent LLMs: The Confucius Framework": 2025,
    "Whose Personae? Synthetic Persona Experiments in LLM Research and Pathways to "
    "Transparency": 2025,
    "Answering Developer Questions with Annotated Agent-Discovered Program Traces": 2025,
    "RedAgent: An Autonomous Agent for Context-aware Red Teaming of LLM Jailbreaks": 2026,
    "Cradle: Empowering Foundation Agents towards General Computer Control": 2024,
    "The potential existential threat of large language models to online survey research": 2025,
    "Agent-as-a-Judge: Evaluating Agents with Agents": 2024,
    "AI Agent Traps": 2026,
    "MELON: Provable Defense Against Indirect Prompt Injection Attacks in AI Agents": 2025,
    "Ethical Coordination of LLM Multi-Agent Systems": 2026,
    "WOLF: Werewolf-based Observations for LLM Deception and Falsehoods": 2025,
}


def source_type(url: str) -> str:
    u = url.lower()
    if "arxiv.org" in u:
        return "arXiv"
    if any(k in u for k in ["openreview", "aclanthology", "neurips", "thecvf", "preprints.org",
                            "ssrn"]):
        return "open venue/preprint"
    if any(k in u for k in ["acm.org", "ieee", "sciencedirect", "nature.com/articles/s",
                            "doi.org", "pnas", "mdpi", "frontiersin", "springer"]):
        return "publisher"
    return "web article/blog"


def guess_year(title: str, url: str) -> int | None:
    if title in YEAR_OVERRIDES:
        return YEAR_OVERRIDES[title]
    m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{2})(\d{2})\.\d{4,5}", url)
    if m:
        return 2000 + int(m.group(1))
    for pat in [r"s4\d{4}-0(2\d)-", r"d41586-0(2\d)-", r"(?:CVPR|ACL|acl)[-_]?(20\d\d)",
                r"aclanthology\.org/(20\d\d)", r"preprints\.org/manuscript/(20\d\d)",
                r"/(20[12]\d)/"]:
        m = re.search(pat, url)
        if m:
            y = int(m.group(1))
            return y + 2000 if y < 100 else y
    return None


def age_group(year: int | None) -> str:
    # Nova Lite v1 was released in Dec 2024, so 2025+ papers cannot be in its training data.
    if year is None or pd.isna(year):
        return "unknown"
    if year <= 2023:
        return "classic (<=2023)"
    if year == 2024:
        return "2024"
    return "new (2025+)"


def load_document_list() -> pd.DataFrame:
    """Read the shared CSV (first line is a title row) and add helper columns."""
    df = pd.read_csv(config.DOCUMENTS_CSV, skiprows=1)
    df.columns = [c.strip() for c in df.columns]
    df["URL"] = df["URL"].astype(str).str.strip()
    df["Title"] = df["Title"].astype(str).str.strip()
    df = df.reset_index(drop=True)
    df["doc_id"] = [f"D{i + 1:03d}" for i in range(len(df))]        # unique (Num has a duplicate)
    norm = df["Title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    first = {}
    canon = []
    for did, t in zip(df["doc_id"], norm):
        first.setdefault(t, did)
        canon.append(first[t])
    df["canonical_id"] = canon
    df["is_duplicate"] = df["doc_id"] != df["canonical_id"]
    df["group"] = df["Category"].map(category_group)
    df["source_type"] = df["URL"].map(source_type)
    df["year"] = [guess_year(t, u) for t, u in zip(df["Title"], df["URL"])]
    df["age_group"] = df["year"].map(age_group)
    df["arxiv_id"] = df["URL"].str.extract(r"(\d{4}\.\d{4,5})", expand=False)
    return df


def load_inventory() -> pd.DataFrame:
    """doc_inventory.csv if step 2 has run, else the plain cleaned list."""
    if config.DOC_INVENTORY.exists():
        return pd.read_csv(config.DOC_INVENTORY, dtype={"arxiv_id": str, "Num": str})
    return load_document_list()


# --------------------------------------------------------------------- mapping
class DocMapper:
    """Maps a chunk (its source URI or, as fallback, its text) to a canonical doc id."""

    def __init__(self, inventory: pd.DataFrame | None = None):
        if inventory is None:
            inventory = load_inventory()
        self.inv = inventory
        self.by_file: dict[str, str] = {}
        if "matched_file" in inventory.columns:
            for f, cid in zip(inventory["matched_file"], inventory["canonical_id"]):
                if isinstance(f, str) and f:
                    self.by_file[normalise_name(f)] = cid
        self.by_arxiv = {a: c for a, c in zip(inventory["arxiv_id"], inventory["canonical_id"])
                         if isinstance(a, str)}
        self.titles = dict(zip(inventory["canonical_id"], inventory["Title"]))
        self.canonical = dict(zip(inventory["doc_id"], inventory["canonical_id"]))

    def raw_doc_id(self, source: str | None) -> str | None:
        """Row id WITHOUT merging duplicates (shows if both copies of a paper are indexed)."""
        m = re.match(r"\s*(\d{1,3})\s*-\s*",
                     PurePosixPath(unquote(source or "").replace("\\", "/")).name)
        return f"D{int(m.group(1)):03d}" if m else None

    @lru_cache(maxsize=4096)
    def source_to_doc(self, source: str | None) -> str | None:
        if not source:
            return None
        # The endpoint names files "<row number> - <short title>.pdf" (e.g. "175 - WOLF.pdf").
        # The row number equals our doc_id (D175), NOT the list's 'Num' column.
        base = PurePosixPath(unquote(source).replace("\\", "/")).name
        m = re.match(r"\s*(\d{1,3})\s*-\s*", base)
        if m and f"D{int(m.group(1)):03d}" in self.canonical:
            return self.canonical[f"D{int(m.group(1)):03d}"]
        name = normalise_name(source)
        if name in self.by_file:
            return self.by_file[name]
        m = re.search(r"(\d{4}\.\d{4,5})", source)
        if m and m.group(1) in self.by_arxiv:
            return self.by_arxiv[m.group(1)]
        if self.by_file:
            best = process.extractOne(name, list(self.by_file), scorer=fuzz.ratio,
                                      processor=utils.default_process)
            if best and best[1] >= 90:
                return self.by_file[best[0]]
        scorer = fuzz.token_set_ratio if len(name.split()) >= 2 else fuzz.partial_ratio
        best = process.extractOne(name, self.titles, scorer=scorer,
                                  processor=utils.default_process)
        if best and best[1] >= 90 and len(name) >= 4:
            return best[2]
        return None

    def chunk_doc_ids(self, chunks: list[Chunk]) -> list[str | None]:
        return [self.source_to_doc(c.source) for c in chunks]
