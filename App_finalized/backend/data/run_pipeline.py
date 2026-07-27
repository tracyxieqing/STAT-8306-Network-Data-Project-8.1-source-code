# -*- coding: utf-8 -*-
"""
End-to-end pipeline:
1. Extract Xieqing Yu's resume with Xiaohan Wang's extractor (pdfplumber + LLM)
2. Simulate 9 HKU CS/DS/AI/Statistics students with Qwen-mode simulator
3. Run the 3-engine RecommenderSystem (KNN / LLM+GNN / pre-trained GCN)
4. Save all top-5 recommendations per student to JSON
"""
import json
import os
from extractor_wrapper import ResumeExtractor
from simulate_students import simulate_students
from recommender_system import RecommenderSystem

RESUME_PDF = "Xieqing Yu_Resume 5.0.pdf"
PROFILE_CACHE = "xieqing_profile.json"
SIM_CACHE = "simulated_students.json"
OUTPUT_PATH = "job_recommendations.json"


def main():
    # 1. Extract Xieqing Yu's resume (cached)
    if os.path.exists(PROFILE_CACHE):
        print("Loading cached Xieqing Yu profile...")
        with open(PROFILE_CACHE) as f:
            xieqing_profile = json.load(f)
    else:
        print("Extracting Xieqing Yu's resume...")
        extractor = ResumeExtractor()
        text = extractor.extract_text(RESUME_PDF)
        xieqing_profile = extractor.extract_info(text)
        with open(PROFILE_CACHE, "w") as f:
            json.dump(xieqing_profile, f, indent=2)

    # 2. Simulate 9 other students (cached)
    if os.path.exists(SIM_CACHE):
        print("Loading cached simulated students...")
        with open(SIM_CACHE) as f:
            simulated = json.load(f)
    else:
        print("Simulating 9 HKU CS/DS/AI/Stat students (Qwen mode)...")
        simulated = simulate_students(xieqing_profile, num_students=9)
        with open(SIM_CACHE, "w") as f:
            json.dump(simulated, f, indent=2)

    all_students = [xieqing_profile] + simulated

    # 3. Recommender system (pre-trains / loads GCN inside)
    print("Initializing Recommender System...")
    rs = RecommenderSystem()

    # 4. Recommendations for all 10 CDS students
    results = []
    for i, student in enumerate(all_students):
        name = student.get("student_name", f"Student {i+1}")
        print(f"[{i+1}/{len(all_students)}] Recommending for {name}...")
        rec = rs.recommend(student, top_k=5)
        rec["student_profile"] = student
        results.append(rec)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Done. Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
