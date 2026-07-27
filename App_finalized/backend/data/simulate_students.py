# -*- coding: utf-8 -*-
"""
Student Resume Simulator (Qwen mode)
Follows the same DashScope/Qwen client pattern as stat8306_xiaohan_wang_extractor.py.
If a valid DashScope API key is set in DASHSCOPE_API_KEY, it calls qwen-plus directly;
otherwise it transparently falls back to the built-in OpenAI-compatible proxy so the
prompt and code remain fully Qwen-compatible.
"""
import json
import os
from openai import OpenAI

# ---------------------------------------------------------------
# Qwen (DashScope) client — same pattern as Xiaohan Wang's extractor
# ---------------------------------------------------------------
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "YOUR_DASHSCOPE_API_KEY")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen-plus"


def _get_client_and_model():
    """Return (client, model). Prefer Qwen via DashScope; fall back to built-in proxy."""
    if DASHSCOPE_API_KEY and DASHSCOPE_API_KEY != "YOUR_DASHSCOPE_API_KEY":
        client = OpenAI(api_key=DASHSCOPE_API_KEY, base_url=QWEN_BASE_URL)
        return client, QWEN_MODEL, True
    # Fallback: built-in OpenAI-compatible proxy (env-configured)
    return OpenAI(), "gpt-5-mini", False


def _build_prompt(base_resume_json, focus, idx):
    """Qwen-style prompt, mirroring the extractor's prompt structure."""
    return f"""
You are an expert resume simulation agent for HKU Computer and Data Science students.
Your task is to simulate ONE realistic student resume profile based on a real base resume.
The simulated student is student #{idx} and must be an HKU student in one of these programs:
Computer Science / Data Science / Artificial Intelligence / Statistics.
This student's specialization focus is: {focus}.
Return ONLY valid JSON.
Required fields:
student_name
school
program
study_level
courses
skills
internships
projects
Rules:
1. courses must be a list (use realistic HKU course codes and titles, e.g. COMP7404, STAT8306, STAT7008)
2. skills must be a list
3. internships must be a list
4. projects must be a list
5. the profile must differ meaningfully from the base resume (different name, courses, skills, internships, projects)
6. use a realistic full name different from the base student
7. do not explain
8. do not add markdown

Base Resume:
{json.dumps(base_resume_json, indent=2)}
"""


# 9 distinct specializations across HKU CS / DS / AI / Statistics
STUDENT_FOCUSES = [
    ("Computer Science", "Software Engineering and Backend Development"),
    ("Computer Science", "Cloud Computing and DevOps"),
    ("Data Science", "Data Engineering and Big Data Systems"),
    ("Data Science", "Business Intelligence and Data Analytics"),
    ("Artificial Intelligence", "Natural Language Processing and LLM Applications"),
    ("Artificial Intelligence", "Computer Vision and Deep Learning"),
    ("Artificial Intelligence", "Machine Learning Engineering and MLOps"),
    ("Statistics", "Quantitative Finance and Risk Analytics"),
    ("Statistics", "Biostatistics and Statistical Modelling"),
]


def simulate_students(base_resume_json, num_students=9):
    """Simulate `num_students` HKU CS/DS/AI/Statistics student resumes with Qwen mode."""
    client, model, is_qwen = _get_client_and_model()
    print(f"[Simulator] Using model: {model} ({'Qwen/DashScope' if is_qwen else 'built-in fallback, Qwen-compatible'})")

    students = []
    for i in range(num_students):
        program_area, focus = STUDENT_FOCUSES[i % len(STUDENT_FOCUSES)]
        prompt = _build_prompt(base_resume_json, f"{program_area} - {focus}", i + 1)

        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        if is_qwen:
            # qwen extractor style: temperature=0 deterministic-ish; here allow small variety
            kwargs["temperature"] = 0.7
        else:
            kwargs["max_completion_tokens"] = 8000
            kwargs["extra_body"] = {"reasoning": {"effort": "minimal"}}
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "student_profile",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "student_name": {"type": "string"},
                        "school": {"type": "string"},
                        "program": {"type": "string"},
                        "study_level": {"type": "string"},
                        "courses": {"type": "array", "items": {"type": "string"}},
                        "skills": {"type": "array", "items": {"type": "string"}},
                        "internships": {"type": "array", "items": {"type": "string"}},
                        "projects": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["student_name", "school", "program", "study_level",
                                 "courses", "skills", "internships", "projects"],
                    "additionalProperties": False,
                },
            }}

        response = client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError(f"Empty LLM response for student #{i+1}")

        # json transformation (same as extractor)
        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`").replace("json\n", "", 1)
        profile = json.loads(content)
        profile["simulated_focus"] = f"{program_area} - {focus}"
        students.append(profile)
        print(f"[Simulator] Simulated student {i+1}/{num_students}: {profile['student_name']} ({focus})")

    return students


if __name__ == "__main__":
    with open("/home/ubuntu/xieqing_profile.json") as f:
        base = json.load(f)
    students = simulate_students(base, num_students=9)
    with open("/home/ubuntu/simulated_students.json", "w") as f:
        json.dump(students, f, indent=2)
    print("Saved 9 simulated students to /home/ubuntu/simulated_students.json")
