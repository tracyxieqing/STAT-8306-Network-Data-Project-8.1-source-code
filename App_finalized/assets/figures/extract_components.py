import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from concept_map import CONCEPT_PATTERNS, SKILL_PATTERNS

RAW = Path(__file__).resolve().parents[2] / "data"
SRC = RAW / "data_1(1).csv"
DST = RAW / "data_1_filled.csv"

# Tech terms common in postings but outside the knowledge-map vocabulary.
# Only phrases here - matches are emitted verbatim from the source text.
EXTRA_PHRASES = [
    "django", "flask", "fastapi", "spring", "spring boot", "hibernate",
    "react", "angular", "vue", "jquery", "bootstrap", "html", "css",
    "php", "ruby on rails", "ruby", ".net", "asp.net", "rest api", "rpc",
    "json", "xml", "soap", "web services", "microservices",
    "selenium", "junit", "pyunit", "pytest", "unit testing",
    "integration testing", "test automation", "automated testing", "qa",
    "maven", "gradle", "android", "ios", "swift", "kotlin", "objective-c",
    "mysql", "postgresql", "postgres", "sql server", "oracle", "db2",
    "teradata", "mongodb", "redis", "elasticsearch", "kibana",
    "tomcat", "nginx", "apache", "terraform", "ansible", "puppet",
    "salesforce", "sap", "informatica", "ssis", "ssrs", "alteryx",
    "talend", "qlik", "vba", "perl", "rust", "c programming",
    "shell scripting", "powershell", "graphql", "grpc",
    "communication skills", "verbal and written communication",
    "problem solving", "problem-solving", "analytical skills",
    "team player", "teamwork", "leadership", "project management",
    "stakeholder management", "attention to detail", "time management",
]

# Lines starting with these verbs read as duties; used only for the
# fallback when the description has no explicit responsibilities section.
ACTION_VERBS = set("""develop design build create implement write maintain
manage lead analyze analyse collaborate support ensure test deploy monitor
optimize optimise coordinate deliver drive partner own define translate
gather produce provide perform conduct review improve contribute participate
communicate prepare research evaluate integrate automate troubleshoot debug
document mentor architect work""".split())

SECTION_START = re.compile(
    r"responsibilit|duties|what you.?ll do|your role|the role|day.to.day",
    re.IGNORECASE)
SECTION_END = re.compile(
    r"requirement|qualification|skills?\b|about (us|the)|benefits|what we|"
    r"who you|experience\s*:|education|nice to have|preferred", re.IGNORECASE)

STOPWORDS = set("""the and for with from that this will your our are you
have has been being what when where who how all any can could should would
may might must a an in on at by of to as is it its or be we they i not no
job description work team years experience strong good ability knowledge
looking required preferred plus etc using use skills skill role position
candidate applicant company club client business please apply""".split())


def build_matcher():
    """One alternation over every known phrase, longest-first so multiword
    phrases win over their prefixes; word-boundary + plural rules mirror
    concept_map._compile."""
    phrases = {p for pat in (CONCEPT_PATTERNS, SKILL_PATTERNS)
               for lst in pat.values() for p in lst}
    phrases.update(p.lower() for p in EXTRA_PHRASES)
    parts = []
    for p in sorted(phrases, key=len, reverse=True):
        rx = re.escape(p)
        if p[0].isalnum():
            rx = r"\b" + rx
        if p[-1].isalnum():
            rx += (r"(?:e?s)?\b" if len(p) >= 3 else r"\b")
        parts.append(rx)
    return re.compile("(?:" + "|".join(parts) + ")", re.IGNORECASE)


def extract_skills(matcher, text, limit=25):
    """Verbatim tech/soft-skill mentions, first occurrence order, deduped."""
    seen, out = set(), []
    for m in matcher.finditer(text):
        term = m.group(0).strip()
        key = term.lower().rstrip("s")
        if key not in seen:
            seen.add(key)
            out.append(term)
        if len(out) >= limit:
            break
    return out


def extract_responsibilities(description, max_chars=450):
    """Verbatim duty lines: an explicit responsibilities section if present,
    otherwise lines that start with an action verb. NA when neither exists —
    never synthesized."""
    lines = [ln.strip(" \t-•*·") for ln in description.splitlines()]
    lines = [ln for ln in lines if ln]

    picked = []
    for i, ln in enumerate(lines):
        if SECTION_START.search(ln) and len(ln) < 60:
            for follow in lines[i + 1:]:
                if SECTION_END.search(follow) and len(follow) < 60:
                    break
                picked.append(follow)
                if sum(len(p) for p in picked) > max_chars:
                    break
            break
    if not picked:
        for ln in lines:
            first = re.split(r"\W+", ln.lower(), maxsplit=1)[0]
            if first in ACTION_VERBS or ln.lower().startswith(
                    ("responsible for", "you will")):
                picked.append(ln)
            if sum(len(p) for p in picked) > max_chars:
                break
    text = "; ".join(picked)
    return text[:max_chars].rstrip("; ") if picked else "NA"


def keyword_scores(rows):
    """Document frequencies for TF-IDF keyword ranking."""
    df = Counter()
    for row in rows:
        toks = set(re.findall(r"[a-z]{4,}", row["description"].lower()))
        df.update(t for t in toks if t not in STOPWORDS)
    return df


def extract_keywords(row, skills, df, n_docs, limit=18):
    """Skills + title tokens + the most distinctive description tokens
    (all verbatim in-source)."""
    seen, out = set(), []

    def add(term):
        key = term.lower().rstrip("s")
        if key and key not in seen and len(out) < limit:
            seen.add(key)
            out.append(term)

    for s in skills:
        add(s)
    for tok in re.findall(r"[A-Za-z][A-Za-z+#./-]{2,}", row["title"]):
        if tok.lower() not in STOPWORDS:
            add(tok)
    toks = re.findall(r"[a-z]{4,}", row["description"].lower())
    tf = Counter(t for t in toks if t not in STOPWORDS)
    scored = sorted(((c * math.log(n_docs / (1 + df[t])), t)
                     for t, c in tf.items() if df[t] > 1), reverse=True)
    for _, t in scored[:8]:
        add(t)
    return out


def main():
    if not SRC.exists():
        sys.exit(f"input not found: {SRC}")
    with open(SRC, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        rows = []
        for values in reader:
            if len(values) != len(header) or not values[0].strip():
                continue
            rows.append({"title": values[0].strip(),
                         "description": values[1].strip()})
    print(f"read {len(rows)} rows from {SRC.name}")

    matcher = build_matcher()
    df = keyword_scores(rows)
    n_na_resp = n_no_skill = 0
    skill_counts = []

    with open(DST, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Title", "Description", "Skills", "Responsibilities",
                    "Keywords"])
        for row in rows:
            text = row["title"] + "\n" + row["description"]
            skills = extract_skills(matcher, text)
            resp = extract_responsibilities(row["description"])
            kws = extract_keywords(row, skills, df, len(rows))
            skill_counts.append(len(skills))
            n_na_resp += resp == "NA"
            n_no_skill += not skills
            w.writerow([row["title"], row["description"],
                        "; ".join(skills) if skills else "NA",
                        resp,
                        "; ".join(kws) if kws else "NA"])

    avg = sum(skill_counts) / max(len(skill_counts), 1)
    print(f"wrote {DST.name}: {len(rows)} rows")
    print(f"  skills/row avg {avg:.1f}; rows with no skill found: "
          f"{n_no_skill}")
    print(f"  responsibilities = NA (none stated in source): {n_na_resp} "
          f"({n_na_resp / max(len(rows), 1):.1%})")


if __name__ == "__main__":
    main()
