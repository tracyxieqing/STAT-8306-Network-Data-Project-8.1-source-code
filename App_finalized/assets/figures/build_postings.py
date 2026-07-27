"""Attach the job-posting datasets to the Course & Job Knowledge Map.

Inputs (../../data/):
  data_1(1).csv    700 synthetic postings, ';'-separated, header has the
                   typo 'Respnsibilities' (normalized here)
  data_23(1).csv   3,193 postings scraped from LinkedIn/Glassdoor/Indeed,
                   ','-separated; Skills/Responsibilities/Keywords were
                   LLM-extracted and validated separately (see the
                   validation report in the cleaning workspace)

Outputs (../data/):
  nodes_postings.csv          posting:* nodes (description truncated to keep
                              the file reviewable; source file + row keep the
                              full-text linkage)
  edges_posting_job.csv       posting --belongs_to--> job category
  edges_posting_concept.csv   posting --requires--> concept
  reports/skills_unmatched.csv  skill terms not covered by concept_map.py,
                              by frequency - the reconciliation worklist with
                              the resume-keyword vocabulary (ahahah's part)

Standard library only.
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from concept_map import match_concepts, match_skills

RAW = Path(__file__).resolve().parents[2] / "data"
DATA_OUT = Path(__file__).resolve().parents[1] / "data"
def resolve_inputs():
    """(filename, delimiter, source tag) triples. data_1's extraction
    columns are empty in the raw file; if extract_components.py has produced
    data_1_filled.csv, use that instead."""
    d1 = ("data_1_filled.csv" if (RAW / "data_1_filled.csv").exists()
          else "data_1(1).csv")
    return [
        (d1, ";", "synthetic"),
        ("data_23(1).csv", ",", "scraped"),
    ]
NA_VALUES = {"", "na", "n/a", "none", "null"}

# --- output tidying -----------------------------------------------------
# Map typographic punctuation to ASCII, turn decorative symbols into spaces.
_TRANSLATE = str.maketrans({
    "–": "-", "—": "-", "‒": "-", "―": "-",
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "•": " ", "·": " ", "●": " ", "▪": " ", "|": " ",
    "*": " ", "%": " ", "_": " ",
})
# Anything else that is not a word char (covers CJK/accented letters),
# whitespace, or plain punctuation gets dropped - emoji, box art, etc.
_DISALLOWED = re.compile(r"[^\w\s.,;:()/&+#'\"!?-]")


def clean_text(text, collapse_newlines=True):
    """Tidy scraped text: normalize punctuation, strip decorative symbols
    and emoji, collapse whitespace. Keeps letters in any language."""
    t = (text or "").translate(_TRANSLATE)
    t = _DISALLOWED.sub(" ", t)
    if collapse_newlines:
        t = re.sub(r"\s+", " ", t)
    else:
        t = re.sub(r"[ \t]+", " ", t)
    return t.strip(" -;,.")

# Title rules checked in order - specific before generic - so that e.g.
# "Machine Learning Engineer" is not swallowed by the generic "engineer".
# Portuguese/Chinese needles cover the multi-market scrape (BR/CN postings).
TITLE_RULES = [
    ("job:machine_learning_engineer", ["machine learning engineer",
        "ml engineer", "mlops", "machine learning"]),
    ("job:ai_research_scientist", ["research scientist", "research engineer",
        "ai researcher", "applied scientist", "ai/ml", "gen ai", "genai",
        "artificial intelligence"]),
    ("job:data_engineer", ["data engineer", "etl developer",
        "analytics engineer", "big data", "databricks",
        "database administrator", "dba", "engenheiro de dados"]),
    ("job:data_scientist", ["data scientist", "decision scientist",
        "data science", "cientista de dados", "数据科学"]),
    ("job:bi_analyst", ["business intelligence", "bi analyst", "bi developer",
        "power bi", "powerbi", "tableau", "mis analyst", "mis officer"]),
    ("job:product_analyst", ["product analyst", "growth analyst",
        "marketing analyst", "marketing data"]),
    ("job:quantitative_analyst", ["quantitative", "quant "]),
    ("job:cloud_devops_engineer", ["devops", "cloud engineer",
        "site reliability", "sre", "platform engineer", "infrastructure",
        "cloud architect", "systems administrator", "network engineer",
        "administrator", "sysadmin", "cybersecurity", "security"]),
    ("job:data_analyst", ["data analyst", "data analytics", "analyst",
        "analytics", "data analysis", "analista de dados", "analista dados",
        "análise de dados", "data associate", "data researcher",
        "data collector", "data intern", "数据"]),
    ("job:software_engineer", ["developer", "software engineer", "programmer",
        "full stack", "full-stack", "backend", "back end", "frontend",
        "front end", "engineer", "architect", "sdet", "qa", "tester",
        "python", "sql"]),
]

# Fallback for masked/uninformative titles (the scrape anonymizes some titles
# to "**** *******"): look for the role name in skills/keywords/description.
# Multiword phrases only, so free text does not misfire on e.g. "engineer".
FALLBACK_RULES = [
    ("job:machine_learning_engineer", ["machine learning engineer"]),
    ("job:data_scientist", ["data scientist", "cientista de dados",
        "data science"]),
    ("job:data_engineer", ["data engineer", "engenheiro de dados"]),
    ("job:bi_analyst", ["business intelligence"]),
    ("job:ai_research_scientist", ["research scientist"]),
    ("job:quantitative_analyst", ["quantitative analyst"]),
    ("job:cloud_devops_engineer", ["devops engineer"]),
    ("job:data_analyst", ["data analyst", "analista de dados",
        "data analysis"]),
    ("job:software_engineer", ["software engineer", "software developer",
        "backend developer", "web developer"]),
]


def _first_match(rules, text):
    for job_id, needles in rules:
        if any(n in text for n in needles):
            return job_id
    return ""


def classify_posting(title, body_text):
    """Map a posting to one job:* category: title rules first, then the
    multiword fallback over the posting body ('' if neither fires)."""
    job_id = _first_match(TITLE_RULES, (title or "").lower())
    return job_id or _first_match(FALLBACK_RULES, (body_text or "").lower())


def split_list(field):
    """Split an LLM-extracted list field (semicolon-first, comma fallback)."""
    if field is None or field.strip().lower() in NA_VALUES:
        return []
    sep = ";" if ";" in field else ","
    return [s.strip() for s in field.split(sep) if s.strip()]


def normalize_header(name):
    n = (name or "").strip().lower()
    return "responsibilities" if n == "respnsibilities" else n


def read_postings(path, delimiter, source):
    """Yield normalized posting dicts; tolerate malformed rows."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=delimiter)
        try:
            header = [normalize_header(h) for h in next(reader)]
        except StopIteration:
            sys.exit(f"{path.name}: empty file")
        for i, values in enumerate(reader, start=2):
            if len(values) != len(header):
                print(f"  ! {path.name} line {i}: {len(values)} fields "
                      f"(expected {len(header)}), skipped")
                continue
            row = dict(zip(header, values))
            if not (row.get("title") or "").strip():
                continue
            title = clean_text(row["title"])
            if not re.search(r"\w", title):
                title = "(masked title)"  # scrape anonymized it to "*** ***"
            yield {
                "title": title,
                "description": clean_text(row.get("description")),
                "skills": [clean_text(s) for s in split_list(row.get("skills"))],
                "keywords": [clean_text(k)
                             for k in split_list(row.get("keywords"))],
                "source": source,
                "source_file": path.name,
                "source_row": i,
            }


def main():
    postings, seen_hash = [], set()
    duplicates = 0
    for fname, delim, source in resolve_inputs():
        path = RAW / fname
        if not path.exists():
            sys.exit(f"input not found: {path}")
        n_before = len(postings)
        for p in read_postings(path, delim, source):
            h = hash((p["title"], p["description"][:300]))
            if h in seen_hash:
                duplicates += 1
                continue
            seen_hash.add(h)
            postings.append(p)
        print(f"  {fname}: {len(postings) - n_before} postings "
              f"({source})")
    print(f"  dropped {duplicates} exact duplicates")

    node_rows, job_edges, concept_edges, skill_edges = [], [], [], []
    unmatched = Counter()
    unclassified_titles = Counter()
    for i, p in enumerate(postings, start=1):
        pid = f"posting:{p['source'][:3]}_{i:04d}"
        body = "; ".join(p["skills"] + p["keywords"]) + " " + p["description"]
        job_id = classify_posting(p["title"], body)
        if job_id:
            job_edges.append((pid, job_id, "belongs_to", 1))
        else:
            unclassified_titles[p["title"]] += 1

        # skills + keywords are the LLM-verified signal, so match on them
        # when present. Rows whose extraction columns are empty (all of
        # data_1) fall back to deterministic vocabulary matching on the raw
        # title + description - faithful by construction, flagged in `basis`.
        if p["skills"] or p["keywords"]:
            match_text = ("; ".join(p["skills"] + p["keywords"])
                          + " " + p["title"])
            basis = "extracted"
        else:
            match_text = p["title"] + " " + p["description"]
            basis = "description"
        for cid in sorted(match_concepts(match_text)):
            concept_edges.append((pid, cid, "requires", 1, basis))
        for sid in sorted(match_skills(match_text)):
            skill_edges.append((pid, sid, "requires", 1, basis))
        for s in p["skills"]:
            if not match_concepts(s) and not match_skills(s):
                unmatched[s.lower()] += 1

        node_rows.append((pid, p["title"], job_id, p["source"],
                          len(p["skills"]), "; ".join(p["skills"]),
                          "; ".join(p["keywords"]),
                          p["description"][:600],
                          p["source_file"], p["source_row"]))

    def write(name, header, rows):
        path = DATA_OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"  wrote {path.relative_to(DATA_OUT.parent)}: {len(rows)} rows")

    write("nodes_postings.csv",
          ["posting_id", "title", "job_id", "source", "n_skills", "skills",
           "keywords", "description_truncated", "source_file", "source_row"],
          node_rows)
    write("edges_posting_job.csv",
          ["source", "target", "relation", "weight"], job_edges)
    write("edges_posting_concept.csv",
          ["source", "target", "relation", "weight", "basis"], concept_edges)
    write("edges_posting_skill.csv",
          ["source", "target", "relation", "weight", "basis"], skill_edges)
    write("reports/skills_unmatched.csv",
          ["skill_term", "count"],
          sorted(unmatched.items(), key=lambda kv: -kv[1]))
    write("reports/titles_unclassified.csv",
          ["title", "count"],
          sorted(unclassified_titles.items(), key=lambda kv: -kv[1]))

    total = len(postings)
    unclassified = sum(unclassified_titles.values())
    print(f"  classified {total - unclassified}/{total} postings "
          f"({unclassified} without a title rule)")
    covered = {e[0] for e in concept_edges} | {e[0] for e in skill_edges}
    by_basis = Counter(e[4] for e in concept_edges + skill_edges)
    print(f"  postings with >=1 concept edge: "
          f"{len({e[0] for e in concept_edges})}/{total}")
    print(f"  postings with >=1 concept or skill edge: {len(covered)}/{total}")
    print(f"  edge basis breakdown: {dict(by_basis)}")


if __name__ == "__main__":
    main()
