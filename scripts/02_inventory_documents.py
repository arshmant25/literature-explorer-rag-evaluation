"""Step 2 - check the document collection (0 endpoint requests).

    python scripts/02_inventory_documents.py --zip path/to/papers.zip      # extracts to data/papers
    python scripts/02_inventory_documents.py --papers-dir data/papers      # if already extracted
    python scripts/02_inventory_documents.py                               # list only, no files

What it does:
1. cleans the shared list: unique doc ids, duplicates, category group, source type, year/age
2. extracts text from every file (pypdf) and flags files with little or no text (scanned?)
3. matches files to list entries (file name + first-page text vs title)
Outputs: data/doc_inventory.csv, data/unmatched_files.csv, results/inventory_summary.md,
         data/extracted_text/*.txt (git-ignored; re-created by this script)
"""
import argparse
import re
import zipfile
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, utils

import _bootstrap  # noqa: F401
from le_eval import config
from le_eval.docs import load_document_list

TEXT_EXT = {".pdf", ".html", ".htm", ".txt", ".md"}


def extract_text(path: Path) -> tuple[str, int, str | None]:
    """Returns (text, n_pages, error)."""
    try:
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = []
            for p in reader.pages:
                try:
                    pages.append(p.extract_text() or "")
                except Exception:  # one broken page should not stop the file
                    pages.append("")
            return "\n".join(pages), len(reader.pages), None
        raw = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix.lower() in (".html", ".htm"):
            raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
            raw = re.sub(r"<[^>]+>", " ", raw)
        return re.sub(r"[ \t]+", " ", raw), 1, None
    except Exception as e:
        return "", 0, f"{type(e).__name__}: {e}"[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, help="papers.zip to extract into data/papers")
    ap.add_argument("--papers-dir", type=Path, default=config.DATA / "papers")
    ap.add_argument("--min-score", type=int, default=80, help="title match threshold (0-100)")
    args = ap.parse_args()

    if args.zip:
        print(f"Extracting {args.zip} -> {args.papers_dir} ...")
        args.papers_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(args.papers_dir)

    df = load_document_list()
    files = []
    if args.papers_dir.exists():
        files = sorted(p for p in args.papers_dir.rglob("*")
                       if p.is_file() and p.suffix.lower() in TEXT_EXT
                       and not p.name.startswith(("._", "~")))
    print(f"{len(df)} list entries, {df['canonical_id'].nunique()} unique titles, "
          f"{len(files)} files found")

    config.TEXT_DIR.mkdir(exist_ok=True)
    file_rows = []
    for i, f in enumerate(files, 1):
        text, n_pages, err = extract_text(f)
        txt_path = config.TEXT_DIR / (f.stem[:120] + ".txt")
        txt_path.write_text(text, encoding="utf-8",errors="replace")
        cpp = len(text) / max(n_pages, 1)
        file_rows.append({"file": str(f.relative_to(args.papers_dir)), "stem": f.stem,
                          "text_file": txt_path.name, "n_pages": n_pages, "n_chars": len(text),
                          "chars_per_page": round(cpp), "low_text": cpp < 300,
                          "extract_error": err, "head": text[:3000].lower()})
        if i % 20 == 0:
            print(f"  extracted {i}/{len(files)}")
    fdf = pd.DataFrame(file_rows)

    # ---- match each list entry to its best file
    match_cols = {"matched_file": [], "match_score": [], "text_file": [], "n_pages": [],
                  "n_chars": [], "low_text": [], "extract_error": []}
    used = set()
    # Files are named "<row number> - <short title>.pdf": the number is our doc_id (D###).
    by_prefix = {}
    for _, r in fdf.iterrows() if len(fdf) else []:
        m = re.match(r"\s*(\d{1,3})\s*-\s*", Path(r["file"]).name)
        if m:
            by_prefix[f"D{int(m.group(1)):03d}"] = r
    for doc_id, title in zip(df["doc_id"], df["Title"]):
        best, best_score = None, 0
        if doc_id in by_prefix:
            best = by_prefix[doc_id]
            # sanity check: does the file's first page mention the title?
            best_score = 100 if fuzz.partial_ratio(
                utils.default_process(title)[:60], utils.default_process(best["head"])) >= 70 \
                else args.min_score   # matched by number, but title not found on page 1
        for _, r in (fdf.iterrows() if len(fdf) and best is None else []):
            stem = r["stem"].replace("_", " ")
            name_scorer = fuzz.token_set_ratio if len(stem.split()) >= 3 else fuzz.ratio
            s = max(name_scorer(title, stem, processor=utils.default_process),
                    fuzz.partial_ratio(utils.default_process(title)[:120],
                                       utils.default_process(r["head"])))
            if s > best_score:
                best, best_score = r, s
        if best is not None and best_score >= args.min_score:
            used.add(best["file"])
            for k in ("text_file", "n_pages", "n_chars", "low_text", "extract_error"):
                match_cols[k].append(best[k])
            match_cols["matched_file"].append(best["file"])
        else:
            for k in ("matched_file", "text_file", "n_pages", "n_chars", "low_text",
                      "extract_error"):
                match_cols[k].append(None)
        match_cols["match_score"].append(best_score)
    for k, v in match_cols.items():
        df[k] = v
    df["has_text"] = df["n_chars"].fillna(0).astype(float) > 1000
    df.to_csv(config.DOC_INVENTORY, index=False)

    unmatched = fdf[~fdf["file"].isin(used)].drop(columns=["head"]) if len(fdf) else fdf
    unmatched.to_csv(config.DATA / "unmatched_files.csv", index=False)

    # ---- summary for the report
    lines = ["# Document inventory\n",
             f"- List entries: {len(df)}; unique titles: {df['canonical_id'].nunique()}",
             f"- Duplicate entries: {int(df['is_duplicate'].sum())} -> "
             + ", ".join(f"{r.Num} '{r.Title[:50]}'" for r in df[df.is_duplicate].itertuples()),
             f"- Repeated 'Num' values: "
             f"{df[df['Num'].duplicated(keep=False)]['Num'].unique().tolist()}",
             f"- Files in ZIP: {len(files)}; matched to list: {len(used)}; "
             f"unmatched files: {len(unmatched)}",
             f"- List entries without a matching file: {int(df['matched_file'].isna().sum())}",
             f"- Files with little/no extractable text (<300 chars/page): "
             f"{int(fdf['low_text'].sum()) if len(fdf) else 'n/a'}",
             f"- Extraction errors: {int(fdf['extract_error'].notna().sum()) if len(fdf) else 'n/a'}",
             "\n## By source type\n", df["source_type"].value_counts().to_markdown(),
             "\n## By age group\n", df["age_group"].value_counts().to_markdown(),
             "\n## By category group\n", df["group"].value_counts().to_markdown(),
             "\n## Entries without a file\n",
             df[df["matched_file"].isna()][["doc_id", "Num", "Title", "source_type"]]
             .to_markdown(index=False)]
    if len(fdf):
        lines += ["\n## Low-text files\n",
                  fdf[fdf["low_text"]][["file", "n_pages", "n_chars"]].to_markdown(index=False)]
    (config.RESULTS / "inventory_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:9]))
    print(f"\nSaved {config.DOC_INVENTORY} and results/inventory_summary.md")
    print("TIP: open doc_inventory.csv and check rows with match_score between 80 and 90.")


if __name__ == "__main__":
    main()
