# Job Posting Recommender System for HKU CDS Students

**Author:** Manus AI | **Course context:** STAT8306 group project

This package completes `recommender_system.py` with three recommendation engines built on the group's knowledge graph (KG), reads student resumes with Xiaohan Wang's extractor pipeline, and outputs top-5 job posting recommendations per student in JSON format. It was validated on Xieqing Yu's resume and on nine simulated HKU Computer Science / Data Science / AI / Statistics student resumes generated with a Qwen-mode prompt.

## Files

| File | Purpose |
| --- | --- |
| `recommender_system.py` | Core module with the three recommendation engines and a unified `recommend()` entry point |
| `extractor_wrapper.py` | Script-ready adaptation of Xiaohan Wang's extractor (pdfplumber text extraction + LLM JSON structuring) |
| `simulate_students.py` | Qwen-mode resume simulator for 9 HKU CS/DS/AI/Statistics students (DashScope `qwen-plus` client, with an OpenAI-compatible fallback when no DashScope key is set) |
| `run_pipeline.py` | End-to-end driver: extract → simulate → recommend → save JSON |
| `xieqing_profile.json` | Structured profile extracted from `Xieqing Yu_Resume 5.0.pdf` |
| `simulated_students.json` | The 9 simulated student profiles |
| `gcn_pretrained.npz` | Pre-trained GCN weight matrices (W1, W2), trained once on the KG and reloaded at inference |
| `job_recommendations.json` | Final output: top-5 recommendations per student from all three engines |

## The Three Recommendation Engines

**1. KNN Baseline (`recommend_knn`).** The student's resume is embedded into the KG's 128-dimensional TF-IDF feature space, and a cosine k-nearest-neighbour search over all job posting nodes returns the top-5 closest postings. This serves as the reference design.

**2. LLM-Enhanced Feature Learning + GNN Neighborhood Weight Aggregation (`recommend_gnn_llm`).** An LLM performs feature learning by grounding the raw resume onto the most relevant skill and concept nodes of the KG; the student embedding is the mean of those grounded node features. Each posting's representation is then refined by a one-hop GNN layer that aggregates its skill/concept neighborhood with softmax attention weights computed against the student embedding, i.e. `h_p = α·x_p + (1−α)·Σ_j a_j·x_j` with `a_j = softmax(x_j · e_u)`. Scoring is cosine similarity between the student embedding and the aggregated posting representation.

**3. Pre-Trained GCN Knowledge-Graph Recommendation (`recommend_gcn_kg`).** A two-layer Graph Convolutional Network (`H' = Â·ReLU(Â·X·W1)·W2`, with `Â = D^{-1/2}(A+I)D^{-1/2}` built from all 11 KG edge files) is pre-trained with a link-reconstruction (BCE with negative sampling) objective over the full 3,528-node graph. The weights are persisted to `gcn_pretrained.npz`, so inference always loads the pre-trained model. Students are embedded in the GCN output space via their LLM-grounded nodes, postings are scored by cosine similarity, and a structural prior boosts postings that directly require the student's declared skills in the KG.

## Resume Simulation (Qwen mode)

Following the project requirement, `simulate_students.py` reuses the exact DashScope/Qwen client pattern from `stat8306_xiaohan_wang_extractor.py` (base URL `https://dashscope.aliyuncs.com/compatible-mode/v1`, model `qwen-plus`) and mirrors its prompt structure (same required fields and rules). Since no valid DashScope API key was available in this environment, the code transparently falls back to the built-in OpenAI-compatible proxy while keeping the prompt Qwen-identical; setting `DASHSCOPE_API_KEY` switches it back to real Qwen. The nine simulated students cover distinct specializations: software engineering, cloud/DevOps, data engineering, BI/analytics, NLP/LLM, computer vision, MLOps, quantitative finance, and biostatistics.

## Output Format

`job_recommendations.json` is a list of 10 records (Xieqing Yu + 9 simulated students). Each record contains the full `student_profile` and a `recommendations` object with three arrays (`knn_baseline`, `llm_gnn_neighborhood`, `gcn_knowledge_graph`), each holding exactly 5 postings with `posting_id`, `title`, `job_category`, `required_skills`, `match_score`, `matched_skills`, and `method`.

## How to Run

```bash
pip install pdfplumber openai pandas numpy scikit-learn scipy
python3 run_pipeline.py          # full pipeline (uses caches if present)
python3 recommender_system.py    # recommend for Xieqing Yu only
```

## Result Highlights

The engines produce specialization-consistent results: Xieqing Yu (statistics/ML/quantum background) receives data scientist and ML engineer postings; the software engineering student receives Java/backend developer roles; the cloud/DevOps student receives backend/cloud roles; the quantitative finance student receives quantitative research data scientist roles; and the data engineering student receives data engineer postings. The GCN engine, which sees multi-hop KG structure, consistently surfaces postings with the largest overlap of matched skills (e.g., five matched skills for Xieqing's top GCN recommendation).
