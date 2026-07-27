"""Build the HKU CDS course side of the Course & Job Knowledge Map.

Input : ../../data/hku_cds_courses.csv  (280 courses scraped from official
        HKU CDS syllabus PDFs; columns include course_code, course_title,
        credits, description, prerequisites, mutually_exclusive,
        source_programs, source_levels)

Output (written to ../data/):
  nodes_courses.csv            course:* nodes with prerequisite depth
  nodes_courses_external.csv   stub nodes for prerequisite codes outside CDS
  edges_course_prereq.csv      prereq --prerequisite--> course (alt_group marks
                               interchangeable OR alternatives)
  edges_course_mutex.csv       course --mutually_exclusive--> course
  edges_course_concept.csv     course --teaches--> concept (vocabulary match)
  edges_course_similarity.csv  course --similar_to--> course (TF-IDF cosine)

Standard library only, so it runs anywhere.
"""

import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from concept_map import match_concepts, match_skills

DATA_IN = Path(__file__).resolve().parents[2] / "data" / "hku_cds_courses.csv"
DATA_OUT = Path(__file__).resolve().parents[1] / "data"

COURSE_CODE_RX = re.compile(r"\b([A-Z]{4})\s?(\d{4})\b")

# --- similarity settings ---
SIM_TOP_K = 3          # keep at most this many neighbours per course
SIM_THRESHOLD = 0.18   # and only if cosine similarity is at least this
STOPWORDS = set("""a an and are as at be by course courses students student
will this the to of in on for with from that which include includes including
introduce introduces introduction basic cover covers covered topics is it its
their they we such how what when also can may these those between using used
use provide provides emphasis learn learning""".split())


def parse_courses(path):
    """Read the scraped syllabus CSV; skip malformed rows but report them."""
    courses = []
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for i, row in enumerate(csv.DictReader(f), start=2):
                code = (row.get("course_code") or "").strip()
                if not COURSE_CODE_RX.fullmatch(code):
                    print(f"  ! line {i}: bad course_code {code!r}, skipped")
                    continue
                courses.append(row)
    except FileNotFoundError:
        sys.exit(f"input not found: {path}")
    return courses


def parse_prereq_groups(text):
    """Parse a prerequisite string into AND-groups of OR-alternatives.

    Grammar observed in the syllabus data:
      - ';' (usually '; and') separates requirements that must ALL be met;
      - within a segment, 'or' lists interchangeable alternatives;
      - a segment with commas / 'and' but no 'or' means every code is required
        (e.g. 'COMP3230, COMP3234 and COMP3355').
    Free-text escape hatches ('special approval', 'equivalent', grade
    conditions) carry no course code and drop out naturally.
    """
    groups = []
    for segment in re.split(r";", text or ""):
        codes = ["".join(m) for m in COURSE_CODE_RX.findall(segment)]
        if not codes:
            continue
        if re.search(r"\bor\b", segment, re.IGNORECASE):
            groups.append(codes)              # one OR-group
        else:
            groups.extend([[c] for c in codes])  # each code its own AND-group
    return groups


def tokenize(text):
    return [t for t in re.findall(r"[a-z]{3,}", (text or "").lower())
            if t not in STOPWORDS]


def tfidf_similarity_edges(courses):
    """Top-k cosine-similar course pairs from description TF-IDF vectors."""
    docs = {c["course_code"]: tokenize(c["course_title"] + " " + c["description"])
            for c in courses}
    df = Counter()
    for toks in docs.values():
        df.update(set(toks))
    n = len(docs)
    vecs = {}
    for code, toks in docs.items():
        tf = Counter(toks)
        vec = {t: (1 + math.log(c)) * math.log(n / df[t])
               for t, c in tf.items() if df[t] > 1}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        vecs[code] = {t: w / norm for t, w in vec.items()}

    def cos(a, b):
        if len(b) < len(a):
            a, b = b, a
        return sum(w * b.get(t, 0.0) for t, w in a.items())

    codes = sorted(vecs)
    best = defaultdict(list)
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            s = cos(vecs[a], vecs[b])
            if s >= SIM_THRESHOLD:
                best[a].append((s, b))
                best[b].append((s, a))
    edges, seen = [], set()
    for a, lst in best.items():
        for s, b in sorted(lst, reverse=True)[:SIM_TOP_K]:
            pair = tuple(sorted((a, b)))
            if pair not in seen:
                seen.add(pair)
                edges.append((f"course:{pair[0]}", f"course:{pair[1]}",
                              "similar_to", round(s, 3)))
    return edges


def prereq_depth(code, groups_by_code, known, memo, stack):
    """Longest prerequisite chain: 1 + max over AND-groups of the easiest
    (min-depth) alternative in each group. External codes count as depth 0."""
    if code in memo:
        return memo[code]
    if code in stack:          # cycle guard (shouldn't happen, but be safe)
        return 0
    stack.add(code)
    depth = 0
    for group in groups_by_code.get(code, []):
        alt = min((prereq_depth(c, groups_by_code, known, memo, stack)
                   for c in group if c in known), default=-1)
        if alt < 0:            # group only references external courses
            alt = 0
        depth = max(depth, alt + 1)
    stack.discard(code)
    memo[code] = depth
    return depth


def write_csv(name, header, rows):
    path = DATA_OUT / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path.name}: {len(rows)} rows")


def main():
    print(f"reading {DATA_IN}")
    courses = parse_courses(DATA_IN)
    print(f"  parsed {len(courses)} courses")
    known = {c["course_code"] for c in courses}

    groups_by_code = {c["course_code"]: parse_prereq_groups(c["prerequisites"])
                      for c in courses}

    # prerequisite + external stub nodes
    prereq_edges, external = [], set()
    for c in courses:
        code = c["course_code"]
        for gi, group in enumerate(groups_by_code[code]):
            for alt in group:
                if alt == code:
                    continue
                if alt not in known:
                    external.add(alt)
                prereq_edges.append((f"course:{alt}", f"course:{code}",
                                     "prerequisite", 1, gi))

    # mutually exclusive
    mutex_edges, seen = [], set()
    for c in courses:
        for m in {"".join(t) for t in COURSE_CODE_RX.findall(
                c.get("mutually_exclusive") or "")}:
            pair = tuple(sorted((c["course_code"], m)))
            if pair not in seen and pair[0] != pair[1]:
                seen.add(pair)
                if m not in known:
                    external.add(m)
                mutex_edges.append((f"course:{pair[0]}", f"course:{pair[1]}",
                                    "mutually_exclusive", 1))

    # teaches edges (concepts and tool skills alike):
    # title matches weigh 2, description-only matches weigh 1
    teach_edges, skill_edges = [], []
    for c in courses:
        cid_course = f"course:{c['course_code']}"
        in_title = match_concepts(c["course_title"])
        in_desc = match_concepts(c["description"])
        for cid in sorted(in_title | in_desc):
            teach_edges.append((cid_course, cid, "teaches",
                                2 if cid in in_title else 1))
        s_title = match_skills(c["course_title"])
        s_desc = match_skills(c["description"])
        for sid in sorted(s_title | s_desc):
            skill_edges.append((cid_course, sid, "teaches",
                                2 if sid in s_title else 1))

    memo = {}
    for code in known:
        prereq_depth(code, groups_by_code, known, memo, set())

    course_rows = [(f"course:{c['course_code']}", c["course_code"],
                    c["course_title"], c["credits"],
                    (c.get("source_levels") or "").strip(),
                    (c.get("source_programs") or "").strip(),
                    memo[c["course_code"]], c["description"])
                   for c in courses]
    ext_rows = [(f"course:{code}", code,
                 "(external to CDS syllabus - stub node)") for code in sorted(external)]

    write_csv("nodes_courses.csv",
              ["course_id", "code", "title", "credits", "level", "programs",
               "prereq_depth", "description"], course_rows)
    write_csv("nodes_courses_external.csv",
              ["course_id", "code", "note"], ext_rows)
    write_csv("edges_course_prereq.csv",
              ["source", "target", "relation", "weight", "alt_group"],
              prereq_edges)
    write_csv("edges_course_mutex.csv",
              ["source", "target", "relation", "weight"], mutex_edges)
    write_csv("edges_course_concept.csv",
              ["source", "target", "relation", "weight"], teach_edges)
    write_csv("edges_course_skill.csv",
              ["source", "target", "relation", "weight"], skill_edges)
    write_csv("edges_course_similarity.csv",
              ["source", "target", "relation", "weight"],
              tfidf_similarity_edges(courses))

    depths = Counter(memo.values())
    print("  prerequisite depth distribution:",
          dict(sorted(depths.items())))


if __name__ == "__main__":
    main()
