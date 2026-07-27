# App Upgrade — Exploration Findings & Implementation Plan

## Existing app (app2/app 2/) — Streamlit + FastAPI
- `frontend/app.py` — single-file Streamlit, pages: Home, Job Recommendation, Market Insights, Skill Gap Analysis, Network Analysis
- `backend/analysis/recommendation.py` — naive skill-overlap matcher (TO BE REPLACED)
- `backend/analysis/network_analysis.py` — builds ad-hoc graph from jobs CSV (244 lines)
- `backend/data/data_loader.py` — expects `data_1_filled.csv` (`;` delim, cols Title/Description/Skills) and `hku_cds_courses.csv` at project root — **BOTH MISSING from the zip (bug to fix)**
- `backend/main.py` + `backend/api/routes.py` — FastAPI wrapper (optional; Streamlit imports backend directly)
- requirements.txt: fastapi, uvicorn, streamlit, pandas, numpy, networkx, plotly

## Jingbo's package (kmb/embeddings+.../)
- `data/` — full KG: 8 node CSVs (concepts, skills, courses(181KB), courses_external, industries, jobs, certificates, postings(3.2MB)), 11 edge CSVs (source,target,relation,weight), features.csv (3,528×128 hashing TF-IDF), features_meta.txt, gcn_pretrained.npz, xieqing_profile.json, simulated_students.json, job_recommendations (1).json, recommender_system.py (OUR three-engine version!), simulate_students.py, run_pipeline.py, network_analysis.py (413 lines), data_loader.py, reports/centrality.csv
- `docs/models_design_details.md` — KEY DOC: edge weight standardization (w_norm ∈ (0,1]: ordinal/3, cosine as-is, log1p(count)/log1p(max)), prediction targets (node class/edge existence/edge weight regression), embedding definition (3 backends: MiniLM 384-d, TF-IDF+SVD 128-d, hashing TF-IDF 128-d shipped), interactive map spec (node color=type, size=demand, edge width=w_norm, hover tooltips), centrality findings (degree/PageRank/betweenness/closeness interpretations), radar plot formula demand(s,i)=Σ_j demand(s,j)·1[i∈ind(j)]/|ind(j)|, curriculum gaps (CI/CD 427 postings 0 courses)
- `docs/figures/` — fig1-fig8 PNGs + knowledge_map.html (1.1MB pyvis, self-contained)
- `scripts/` — backbone.py (w_norm + 400-node backbone), build_interactive_map.py (pyvis), make_radar.py, analyze_centrality.py, build_features.py

## My earlier work (still at /home/ubuntu/)
- recommender_system.py (three engines: KNN cosine, LLM+GNN attention, pre-trained GCN), extractor_wrapper.py (pdfplumber+LLM), simulate_students.py, run_pipeline.py, job_recommendations.json (10 students), gcn_pretrained.npz, xieqing_profile.json, simulated_students.json
- Data expected at /home/ubuntu/data/data/ (from project data.zip)

## Implementation plan (target: fixed_app/ directory, then zip)
Structure: keep Streamlit-based app (user's stack), fix + extend:
1. **backend/data/** — copy full KG data into app (data/ folder inside app), rewrite data_loader.py to load KG CSVs (postings as jobs source), keep parse_resume_json
2. **backend/analysis/recommendation.py** — REPLACE with three-engine RecommenderSystem adapted:
   - Method A: baseline KNN with BOTH Jaccard score and cosine similarity (user explicitly wants jacquard+cosine)
   - Method B: LLM-enhanced GNN w/ attention neighborhood aggregation (LLM optional → lexical grounding fallback so app works offline)
   - Method C: pre-trained GCN (load gcn_pretrained.npz; train if missing)
   - Keep legacy API: recommend(student_profile, top_k) → {recommended_jobs, skill_gaps, suggested_courses} PLUS new recommend_all_methods()
3. **backend/analysis/evaluation.py** — NEW: AUC/F1/Precision@k/Recall@k/NDCG of each method vs baseline using simulated students (ground truth = specialization-consistent job categories + skill overlap labels); comparison table vs online systems (LinkedIn-style popularity baseline, random baseline)
4. **backend/analysis/network_analysis.py** — REPLACE: build graph from real KG edge files w/ w_norm standardization; centrality (degree, PageRank, betweenness, closeness) w/ interpretations; diameter/path analysis; radar data (skill×industry projection)
5. **backend/analysis/career_planning.py** — NEW: job rec → skill gap → course roadmap (rank courses by relevance: course→skill/concept edges covering missing skills, importance-weighted, prereq-ordered) → personalized study plan w/ concept learning order (topological sort of prereqs by tier foundational→intermediate→advanced) + optional LLM assistant text for different CDS levels
6. **backend/analysis/resume_extractor.py** — NEW: pdfplumber + LLM (OpenAI-compatible env / DashScope qwen) with regex fallback → JSON profile
7. **frontend/app.py** — REWRITE with pages:
   - Home (overview, stats)
   - Resume Recognition (ahahah): PDF upload → extracted JSON → top-5 from 3 methods side-by-side
   - Job Recommendation (manual input / JSON upload, 3 methods)
   - Learning Section (NEW, after recommendation): for each recommended job, list courses/skills/concepts/certificates to fulfill requirements w/ tabs
   - Career Planning: skill gap → course roadmap → study plan AI assistant
   - Knowledge Map (Jingbo): embedded interactive pyvis map (regenerate or reuse knowledge_map.html), node/edge legend, embedding design details, weight standardization explanation
   - Network Analysis: centrality w/ interpretations, diameter, radar plots (plotly), curriculum gap findings
   - Model Evaluation: AUC/F1 comparison charts of methods vs baseline + vs online systems
8. requirements.txt update (add pdfplumber, scikit-learn, scipy, pyvis, openai optional)
9. start.sh (linux) + keep start.bat; README_APP.md documenting everything
10. Test: streamlit run + backend import tests + recommendation on xieqing profile end-to-end

## Key decisions
- Copy KG data INTO app dir (self-contained zip)
- LLM calls optional w/ graceful fallback (app must run offline for graders)
- Reuse gcn_pretrained.npz; embeddings = hashing TF-IDF 128-d (deterministic, no deps) consistent w/ features.csv


## STATUS UPDATE (after backend build)
Backend at /home/ubuntu/fixed_app/app/ COMPLETE and tested (test_backend.py all pass, 169s):
- backend/data/data_loader.py: KG loader, 3528 nodes, 21487 edges, w_norm standardization (ordinal/3, cosine as-is, existence=1.0), features (3528,128), node_meta for all types, legacy API preserved
- backend/analysis/recommendation.py: RecommenderSystem(data_loader) w/ recommend_knn (0.5*cosine+0.5*jaccard, extra keys cosine_similarity+jaccard_score), recommend_gnn_llm (attention alpha=0.6), recommend_gcn_kg (pre-trained GCN loaded from data/gcn_pretrained.npz + skill boost), recommend_all_methods(profile, top_k), legacy recommend()/analyze_skill_gap()/set_data(), grounded_nodes(profile). LLM: DashScope qwen-plus if DASHSCOPE_API_KEY else OPENAI_API_KEY (gpt-5-mini) else lexical fallback
- backend/analysis/evaluation.py: Evaluator(rs, dl).evaluate(students, k) → AUC/F1@5/P@5/R@5/NDCG@5 per method + popularity_reference + random_reference + auc_lift_vs_baseline; load_simulated_students() (xieqing + 9 simulated). RESULTS: knn AUC=0.7817 F1=0.0281 P@5=0.58 NDCG=0.8231; llm_gnn AUC=0.7697 P@5=0.40; gcn AUC=0.7771 F1=0.0392 P@5=0.46; popularity AUC=0.7111 P@5=0.16; random AUC=0.484
- backend/analysis/network_analysis.py: NetworkAnalyzer(dl): full graph 3528/21459, backbone 440/1454 (postings aggregated demand edges job→top6 concepts/top4 skills, log-normalized). compute_centrality() (degree/pagerank/betweenness/closeness + interpretations + tables), diameter_analysis() (diameter=10, avg_sp=3.787, center/periphery), radar_data() (8 top skills: Python, JS/TS, Java, Jira/Agile, CI/CD, Linux/shell, R, Excel + curriculum_gaps), export_map_data() (440 nodes w/ color by type, size by demand, tooltip; edges w/ width=w_norm), detect_communities(), get_graph_stats()
- backend/analysis/career_planning.py: CareerPlanner(rs, dl).full_plan(profile, top_k, method) → recommendations, skill_gap (per_job + ranked_gaps), course_roadmap (relevance-ordered, covers, prereq_depth), study_plan (tier-topological concept order, phases 1-3, pacing by study level), ai_narrative (LLM or template)
- backend/analysis/learning_resources.py: LearningResources(rs, dl).build_learning_section(profile, recs) → skills (have/to_learn + courses), concepts (domain/tier/importance + courses), courses (relevance, covers, prerequisites chain), certificates (tests_concepts), summary. Xieqing: 118 skills/47 concepts/10 courses/8 certs
- backend/analysis/resume_extractor.py: extract_profile_from_pdf/text (pdfplumber + qwen/openai LLM + regex fallback w/ FALLBACK_SKILLS vocab, course code regex [A-Z]{4}\d{4})
- data/cache/: xieqing_all_methods.json, xieqing_learning_section.json, xieqing_career_plan.json, network_analysis.json, map_data.json, evaluation.json (precomputed for instant frontend)
- assets/figures/: fig1-8 PNGs, knowledge_map.html (2D pyvis 1.1MB), knowledge_map_3d.html (5.3MB plotly t-SNE), embedding_2d.html (4.9MB plotly t-SNE scatter)
- assets/models_design_details.md: Jingbo's embedding/weights doc
- Xieqing top1: knn=Data Scientist Intern (FormFactor), llm_gnn=Data Scientist (Cadent), gcn=Data Scientist (OCBC Indonesia)

## Frontend pages TO BUILD (frontend/app.py, sidebar radio):
1. Home — overview, stats (3,528 nodes/21,487 edges/3,088 postings/181 courses), architecture, team credits (Theo jobs, Jingbo KG+analysis, ahahah resume, Tracy GNN)
2. Resume Recognition (ahahah) — PDF upload → extractor → JSON view/download → top-5 × 3 methods side-by-side tabs w/ score breakdown (cosine/jaccard for KNN), grounded nodes
3. Job Recommendation — manual input or JSON upload → 3 methods → then link to Learning Section
4. Learning Section — after recommendation: tabs Skills/Concepts/Courses/Certificates from learning_resources (session_state carries recs)
5. Career Planning — full_plan pipeline: recs → skill gap chart → course roadmap (ordered bars) → study plan phases + AI narrative; level selector
6. Knowledge Map (Jingbo) — embedded 2D pyvis html + 3D plotly + embedding 2D scatter (components.html), node/edge legend, embedding model design (3 backends), weight standardization table, prediction-targets table
7. Network Analysis — centrality tabs w/ interpretations + plotly bars, diameter analysis, radar plots (plotly Scatterpolar grid), curriculum gap table, communities
8. Model Evaluation — evaluation.json → AUC/F1/P/R/NDCG grouped bar chart + lift table + protocol + online system context
Frontend must load caches from data/cache/ when present (instant), else compute live with st.cache_resource.
requirements.txt add: pdfplumber, scikit-learn, scipy, openai, streamlit-components builtin. start.sh for linux + start.bat update.
