# -*- coding: utf-8 -*-
"""
Resume Extractor Module (ahahah's resume-recognition page) — based on
Xiaohan Wang's extractor design: pdfplumber pulls raw text from the uploaded
PDF, then an LLM (DashScope Qwen `qwen-plus` when DASHSCOPE_API_KEY is set,
otherwise any OpenAI-compatible endpoint) structures it into the profile JSON:

    {student_name, school, program, study_level, courses[], skills[],
     internships[], projects[]}

A deterministic regex/keyword fallback keeps the page functional with no LLM
key at all (fully offline demo mode).
"""
import json
import os
import re
from typing import Any, Dict, List, Optional

PROFILE_KEYS = ["student_name", "school", "program", "study_level",
                "courses", "skills", "internships", "projects"]

EXTRACT_PROMPT = """You are a resume information extractor for a job \
recommender system serving HKU Computing & Data Science (CDS) students. \
Read the resume text below and return ONLY a JSON object with exactly these \
keys: student_name (string), school (string), program (string), study_level \
(one of Undergraduate/Master/PhD), courses (array of course codes or names), \
skills (array of short skill names), internships (array of objects with \
company, role, description), projects (array of objects with name, \
description). Do not wrap the JSON in markdown fences.

Resume text:
{resume_text}
"""

# a compact skill vocabulary for the offline fallback
FALLBACK_SKILLS = [
    "python", "r", "sql", "java", "c++", "c", "javascript", "typescript",
    "html", "css", "matlab", "sas", "stata", "excel", "tableau", "power bi",
    "machine learning", "deep learning", "nlp", "computer vision",
    "data analysis", "data visualization", "statistics", "probability",
    "pytorch", "tensorflow", "keras", "scikit-learn", "pandas", "numpy",
    "spark", "hadoop", "aws", "azure", "gcp", "docker", "kubernetes",
    "git", "linux", "react", "node.js", "django", "flask", "mongodb",
    "postgresql", "mysql", "time series", "a/b testing", "regression",
    "classification", "clustering", "reinforcement learning", "llm",
    "transformers", "gnn", "graph neural network", "quantitative analysis",
]


def _get_client():
    try:
        from openai import OpenAI
    except ImportError:
        return None, None
    dash = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if dash and dash != "YOUR_DASHSCOPE_API_KEY":
        return (OpenAI(api_key=dash,
                       base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
                "qwen-plus")
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAI(), os.environ.get("RECOMMENDER_LLM_MODEL", "gpt-5-mini")
    return None, None


def extract_text_from_pdf(pdf_path_or_file) -> str:
    """Extract raw text with pdfplumber (accepts a path or a file-like object)."""
    import pdfplumber
    text_parts: List[str] = []
    with pdfplumber.open(pdf_path_or_file) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            text_parts.append(t)
    return "\n".join(text_parts)


def _fallback_parse(text: str) -> Dict[str, Any]:
    low = text.lower()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    name = lines[0][:60] if lines else "Unknown"

    school = "HKU" if ("hong kong" in low or "hku" in low) else "Unknown"
    level = "Master" if re.search(r"\bmsc|master", low) else (
        "PhD" if re.search(r"\bphd|doctor", low) else "Undergraduate")

    prog_match = re.search(
        r"(master|msc|bachelor|beng|basc|bsc)[^\n,;]{0,60}", low)
    program = prog_match.group(0).title() if prog_match else "Unknown"

    courses = sorted(set(re.findall(r"\b[A-Z]{4}\d{4}\b", text)))
    skills = sorted({s for s in FALLBACK_SKILLS if s in low})

    return {
        "student_name": name, "school": school, "program": program,
        "study_level": level, "courses": courses,
        "skills": [s.title() if len(s) > 3 else s.upper() for s in skills],
        "internships": [], "projects": [],
    }


def _coerce_profile(obj: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k in PROFILE_KEYS:
        v = obj.get(k)
        if k in ("courses", "skills", "internships", "projects"):
            out[k] = v if isinstance(v, list) else []
        else:
            out[k] = str(v) if v else "Unknown"
    return out


def extract_profile_from_text(text: str) -> Dict[str, Any]:
    """LLM extraction with deterministic fallback; returns the profile JSON."""
    client, model = _get_client()
    if client is not None:
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "user",
                           "content": EXTRACT_PROMPT.format(resume_text=text[:12000])}],
                max_completion_tokens=3000,
            )
            if model and model.startswith("gpt-5"):
                kwargs["extra_body"] = {"reasoning": {"effort": "minimal"}}
            resp = client.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.M).strip()
            start, end = content.find("{"), content.rfind("}")
            if start >= 0 and end > start:
                return _coerce_profile(json.loads(content[start:end + 1]))
        except Exception as exc:
            print(f"[ResumeExtractor] LLM extraction failed ({exc}); regex fallback")
    return _fallback_parse(text)


def extract_profile_from_pdf(pdf_path_or_file) -> Dict[str, Any]:
    text = extract_text_from_pdf(pdf_path_or_file)
    profile = extract_profile_from_text(text)
    profile["_raw_text_chars"] = len(text)
    return profile
