# -*- coding: utf-8 -*-
"""
HKU CDS Career Intelligence App — upgraded frontend.

Pages
-----
1. Home                 — overview, data statistics, architecture, credits
2. Resume Recognition   — (ahahah) PDF upload -> JSON extraction -> top-5 x 3 methods
3. Job Recommendation   — manual/JSON profile -> three engines -> learning link
4. Learning Section     — skills / concepts / courses / certificates to close gaps
5. Career Planning      — recommendation -> skill gap -> roadmap -> AI study plan
6. Knowledge Map        — (Jingbo) interactive 2D/3D map + embedding design docs
7. Network Analysis     — centrality + diameter + radar plots + curriculum gaps
8. Model Evaluation     — AUC / F1 / P@5 / NDCG@5 vs baseline & references

Run:  streamlit run frontend/app.py   (from the app root)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

APP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_ROOT))

DATA_DIR = APP_ROOT / "backend" / "data"
CACHE_DIR = DATA_DIR / "cache"
ASSETS = APP_ROOT / "assets"
FIGS = ASSETS / "figures"

st.set_page_config(page_title="HKU CDS Career Intelligence",
                   page_icon="🎓", layout="wide")

TYPE_COLOR = {"course": "#2a78d6", "concept": "#1baf7a", "skill": "#eda100",
              "industry": "#008300", "job": "#4a3aa7", "certificate": "#d4699e"}
METHOD_LABEL = {
    "knn_baseline": "KNN Baseline (cosine + Jaccard)",
    "llm_gnn_neighborhood": "LLM-enhanced GNN (neighborhood attention)",
    "gcn_knowledge_graph": "Pre-trained GCN (knowledge graph)",
    "popularity_reference": "Popularity reference (online job board proxy)",
    "random_reference": "Random reference (floor)",
}


# ----------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading knowledge graph & models (first run only)...")
def get_backend():
    from backend.data.data_loader import DataLoader
    from backend.analysis.recommendation import RecommenderSystem
    from backend.analysis.learning_resources import LearningResources
    from backend.analysis.career_planning import CareerPlanner
    dl = DataLoader()
    rs = RecommenderSystem(dl)
    return {"dl": dl, "rs": rs,
            "lr": LearningResources(rs, dl),
            "cp": CareerPlanner(rs, dl)}


@st.cache_resource(show_spinner="Building network analyzer...")
def get_analyzer():
    from backend.analysis.network_analysis import NetworkAnalyzer
    return NetworkAnalyzer(get_backend()["dl"])


def load_cache(name):
    fp = CACHE_DIR / name
    if fp.exists():
        return json.loads(fp.read_text())
    return None


def show_recs_table(recs, key=None):
    rows = []
    for i, r in enumerate(recs, 1):
        row = {
            "#": i, "Title": r["title"], "Category": r["job_category"],
            "Score": r["match_score"],
            "Matched skills": ", ".join(r["matched_skills"]) or "—",
            "Missing skills": ", ".join(r["missing_skills"][:6]) +
                              (" …" if len(r["missing_skills"]) > 6 else ""),
        }
        if "cosine_similarity" in r:
            row["Cosine"] = r["cosine_similarity"]
            row["Jaccard"] = r["jaccard_score"]
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_three_methods(all_methods_result):
    tabs = st.tabs([METHOD_LABEL[m] for m in
                    ("knn_baseline", "llm_gnn_neighborhood", "gcn_knowledge_graph")])
    for tab, m in zip(tabs, ("knn_baseline", "llm_gnn_neighborhood", "gcn_knowledge_graph")):
        with tab:
            show_recs_table(all_methods_result["recommendations"][m])
    gn = all_methods_result.get("grounded_nodes", [])
    if gn:
        with st.expander("Knowledge-graph nodes this resume grounds onto (LLM feature learning)"):
            st.write(", ".join(f"`{g}`" for g in gn))


# ============================================================ page: home
def page_home():
    st.title("🎓 HKU CDS Career Intelligence Platform")
    st.caption("Knowledge-graph powered job recommendation, learning planning "
               "and market analytics for Computing & Data Science students")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("KG nodes", "3,528")
    c2.metric("KG edges", "21,487")
    c3.metric("Job postings", "3,088")
    c4.metric("CDS courses", "181")
    c5.metric("Feature dims", "128")

    st.markdown("""
### What's inside
| Page | What it does | Built on |
|---|---|---|
| **Resume Recognition** | Upload a resume PDF → structured JSON profile → top-5 jobs from **three** engines | pdfplumber + LLM extractor (Xiaohan Wang's design) |
| **Job Recommendation** | Enter/upload a profile and compare KNN, LLM-GNN and pre-trained GCN side by side | 128-d TF-IDF features + knowledge graph |
| **Learning Section** | Courses, skills, concepts & certificates to *fully fulfil* the recommended jobs' requirements | `teaches` / `requires` / `tested_in` edges |
| **Career Planning** | Recommendation → skill-gap → course roadmap → personalized AI study plan | full KG pipeline |
| **Knowledge Map** | Interactive 2D/3D map — hover for info, colors by node type, edge width by weight | Jingbo's embeddings + backbone graph |
| **Network Analysis** | Centrality (4 measures) with interpretations, diameter, skill-demand radars | NetworkX on standardized weights |
| **Model Evaluation** | AUC / F1 / Precision@5 / NDCG@5 of every engine vs baseline & references | 10-student simulated cohort |

### Three recommendation engines
1. **KNN baseline** — traditional nearest-neighbour: `score = ½·cosine(feature space) + ½·Jaccard(skill sets)`
2. **LLM-enhanced GNN** — an LLM grounds the resume onto KG skill/concept nodes; a one-hop GNN aggregates each posting's neighborhood with **softmax attention weights conditioned on the student**
3. **Pre-trained GCN** — a 2-layer graph convolutional network `H = Â·ReLU(Â·X·W₁)·W₂` pre-trained on the whole knowledge graph (link reconstruction), weights persisted and reloaded at inference
""")
    st.info("Team credits — knowledge map & network analysis: **Jingbo** · resume "
            "recognition page: **ahahah** · recommendation engines & evaluation: group · "
            "resume extractor design: **Xiaohan Wang** · validation resume: **Xieqing Yu**")


# ============================================== page: resume recognition
def page_resume():
    st.title("📄 Resume Recognition")
    st.caption("ahahah's page — upload a resume PDF, extract a structured JSON "
               "profile, and get top-5 job recommendations from three different methods")

    up = st.file_uploader("Upload resume (PDF)", type=["pdf"])
    use_demo = st.button("… or use the demo resume (Xieqing Yu)")

    profile = None
    if up is not None:
        with st.spinner("Extracting resume with pdfplumber + LLM…"):
            from backend.analysis.resume_extractor import extract_profile_from_pdf
            try:
                profile = extract_profile_from_pdf(up)
            except Exception as exc:
                st.error(f"Extraction failed: {exc}")
    elif use_demo or st.session_state.get("demo_profile_loaded"):
        fp = DATA_DIR / "xieqing_profile.json"
        if fp.exists():
            profile = json.loads(fp.read_text())
            st.session_state["demo_profile_loaded"] = True

    if profile is None:
        st.stop()

    st.session_state["profile"] = profile
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Extracted profile (JSON)")
        st.json(profile, expanded=False)
        st.download_button("Download profile JSON",
                           json.dumps(profile, indent=2, ensure_ascii=False),
                           file_name="profile.json", mime="application/json")
    with right:
        st.subheader("Profile summary")
        st.write(f"**Name:** {profile.get('student_name','?')}  \n"
                 f"**Program:** {profile.get('program','?')}  \n"
                 f"**Level:** {profile.get('study_level','?')}  \n"
                 f"**Skills:** {len(profile.get('skills', []))} · "
                 f"**Courses:** {len(profile.get('courses', []))} · "
                 f"**Projects:** {len(profile.get('projects', []))}")
        st.write(" ".join(f"`{s}`" for s in profile.get("skills", [])[:20]))

    st.divider()
    st.subheader("Top-5 recommendations — three methods compared")
    cached = load_cache("xieqing_all_methods.json")
    if (st.session_state.get("demo_profile_loaded") and cached
            and profile.get("student_name") == cached.get("student_name")):
        result = cached
    else:
        be = get_backend()
        with st.spinner("Running the three engines…"):
            result = be["rs"].recommend_all_methods(profile, top_k=5)
    st.session_state["all_methods_result"] = result
    render_three_methods(result)
    st.download_button("Download recommendations JSON",
                       json.dumps(result, indent=2, ensure_ascii=False),
                       file_name="recommendations.json", mime="application/json")
    st.success("Next: open the **Learning Section** page to see the courses, skills, "
               "concepts and certificates that close the gaps for these jobs.")


# ============================================== page: job recommendation
def page_recommend():
    st.title("🎯 Job Recommendation")
    st.caption("Compare the three engines on any student profile")

    src = st.radio("Profile source", ["Use last extracted profile", "Manual input",
                                      "Upload profile JSON"], horizontal=True)
    profile = None
    if src == "Use last extracted profile":
        profile = st.session_state.get("profile")
        if profile is None:
            fp = DATA_DIR / "xieqing_profile.json"
            if fp.exists():
                profile = json.loads(fp.read_text())
                st.info("No extracted profile in session — using the demo profile (Xieqing Yu).")
        if profile:
            st.write(f"Profile: **{profile.get('student_name','?')}** — "
                     + ", ".join(profile.get("skills", [])[:12]))
    elif src == "Manual input":
        name = st.text_input("Name", "Test Student")
        level = st.selectbox("Study level", ["Undergraduate", "Master", "PhD"])
        skills = st.text_area("Skills (comma-separated)",
                              "Python, SQL, Machine Learning, Deep Learning, Statistics")
        courses = st.text_input("Courses (comma-separated)", "STAT8306, COMP7404")
        profile = {"student_name": name, "study_level": level,
                   "program": "HKU CDS", "school": "HKU",
                   "skills": [s.strip() for s in skills.split(",") if s.strip()],
                   "courses": [c.strip() for c in courses.split(",") if c.strip()],
                   "projects": [], "internships": []}
    else:
        upj = st.file_uploader("Profile JSON", type=["json"])
        if upj:
            profile = json.load(upj)

    top_k = st.slider("Top-K", 3, 15, 5)
    if profile and st.button("Recommend", type="primary"):
        be = get_backend()
        with st.spinner("Running KNN, LLM-GNN and GCN…"):
            result = be["rs"].recommend_all_methods(profile, top_k=top_k)
        st.session_state["profile"] = profile
        st.session_state["all_methods_result"] = result
        render_three_methods(result)
        st.download_button("Download JSON", json.dumps(result, indent=2),
                           file_name="recommendations.json")
        st.success("Open the **Learning Section** page next to close the skill gaps.")


# ================================================= page: learning section
def page_learning():
    st.title("📚 Learning Section")
    st.caption("Courses, skills, concepts and certificates to fully fulfil the "
               "requirements of your recommended jobs")

    result = st.session_state.get("all_methods_result")
    profile = st.session_state.get("profile")
    if result is None or profile is None:
        cached = load_cache("xieqing_all_methods.json")
        fp = DATA_DIR / "xieqing_profile.json"
        if cached and fp.exists():
            result, profile = cached, json.loads(fp.read_text())
            st.info("Showing the demo student (Xieqing Yu). Run a recommendation first "
                    "to personalize this page.")
        else:
            st.warning("Run a recommendation first (Resume Recognition or Job Recommendation).")
            st.stop()

    method = st.selectbox("Base the learning plan on", 
                          ["llm_gnn_neighborhood", "knn_baseline", "gcn_knowledge_graph"],
                          format_func=lambda m: METHOD_LABEL[m])
    recs = result["recommendations"][method]
    st.write("Target jobs: " + " · ".join(f"**{r['title']}**" for r in recs))

    cached_sec = load_cache("xieqing_learning_section.json")
    if (cached_sec and profile.get("student_name") == "Xieqing Yu"
            and method == "llm_gnn_neighborhood"):
        section = cached_sec
    else:
        be = get_backend()
        with st.spinner("Assembling learning resources from the knowledge graph…"):
            section = be["lr"].build_learning_section(profile, recs)

    s = section["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Skills to learn", f"{s['skills_to_learn']} / {s['skills_total']}")
    c2.metric("Concepts", s["concepts_total"])
    c3.metric("Courses suggested", s["courses_suggested"])
    c4.metric("Certificates", s["certificates_suggested"])

    t1, t2, t3, t4 = st.tabs(["🛠 Skills", "💡 Concepts", "🏫 Courses", "📜 Certificates"])
    with t1:
        only_gap = st.checkbox("Show only skills to learn", True)
        rows = [x for x in section["skills"] if (x["status"] == "to_learn" or not only_gap)]
        st.dataframe(pd.DataFrame([{
            "Skill": x["skill"], "Status": "✅ have" if x["status"] == "have" else "📖 to learn",
            "Needed by (of your top jobs)": x["required_by_recommended_jobs"],
            "Kind": x.get("kind", ""),
            "Courses teaching it": ", ".join(c["code"] for c in x["courses"]) or "—",
        } for x in rows]), use_container_width=True, hide_index=True)
    with t2:
        st.dataframe(pd.DataFrame([{
            "Concept": x["concept"], "Domain": x["domain"], "Tier": x["tier"],
            "Importance": x["importance"],
            "Status": "✅ grounded" if x["status"] == "grounded" else "📖 to learn",
            "Courses": ", ".join(c["code"] for c in x["courses"]) or "—",
        } for x in section["concepts"]]), use_container_width=True, hide_index=True)
    with t3:
        for c in section["courses"]:
            with st.container(border=True):
                st.markdown(f"**{c['code']} — {c['title']}**  "
                            f"(credits: {c['credits']}, prereq depth: {c['prereq_depth']}, "
                            f"relevance: {c['relevance']})")
                st.write("Covers: " + ", ".join(f"`{x}`" for x in c["covers"][:10]))
                if c["prerequisites"]:
                    st.caption("Take first: " + " → ".join(reversed(c["prerequisites"])))
    with t4:
        for cert in section["certificates"]:
            with st.container(border=True):
                st.markdown(f"**{cert['name']}**  ({cert.get('kind','')}) — "
                            f"relevance {cert['relevance']}")
                if cert.get("description"):
                    st.caption(str(cert["description"])[:220])
                st.write("Tests: " + ", ".join(f"`{x}`" for x in cert["tests_concepts"][:8]))


# ================================================== page: career planning
def page_career():
    st.title("🧭 Career Planning")
    st.caption("Job recommendation → skill-gap analysis → course roadmap "
               "(most to least relevant) → personalized AI study plan")

    profile = st.session_state.get("profile")
    if profile is None:
        fp = DATA_DIR / "xieqing_profile.json"
        if fp.exists():
            profile = json.loads(fp.read_text())
            st.info("Using the demo profile (Xieqing Yu) — extract or enter yours first "
                    "to personalize.")
        else:
            st.warning("No profile available."); st.stop()

    col1, col2 = st.columns(2)
    with col1:
        method = st.selectbox("Recommendation engine",
                              ["llm_gnn_neighborhood", "knn_baseline", "gcn_knowledge_graph"],
                              format_func=lambda m: METHOD_LABEL[m])
    with col2:
        level = st.selectbox("CDS student level",
                             ["Undergraduate", "Master", "PhD"],
                             index=["Undergraduate", "Master", "PhD"].index(
                                 profile.get("study_level", "Master")
                                 if profile.get("study_level") in
                                 ("Undergraduate", "Master", "PhD") else "Master"))
    profile = dict(profile); profile["study_level"] = level

    cached = load_cache("xieqing_career_plan.json")
    if (cached and profile.get("student_name") == "Xieqing Yu"
            and method == "llm_gnn_neighborhood" and level == cached.get(
                "study_plan", {}).get("study_level")):
        plan = cached
    else:
        be = get_backend()
        with st.spinner("Building the full career plan…"):
            plan = be["cp"].full_plan(profile, top_k=5, method=method)

    st.subheader("1 · Recommended jobs")
    show_recs_table(plan["recommendations"])

    st.subheader("2 · Skill-gap analysis")
    gaps = plan["skill_gap"]["ranked_gaps"][:15]
    if gaps:
        import plotly.express as px
        df = pd.DataFrame(gaps)
        fig = px.bar(df, x="needed_by_jobs", y="skill", orientation="h",
                     labels={"needed_by_jobs": "# recommended jobs needing it",
                             "skill": ""}, height=420)
        fig.update_layout(yaxis={"categoryorder": "total ascending"},
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    cov = pd.DataFrame([{"Job": j["title"], "Coverage": f'{j["coverage"]*100:.0f}%',
                         "Missing": ", ".join(j["missing_skills"][:6])}
                        for j in plan["skill_gap"]["per_job"]])
    st.dataframe(cov, use_container_width=True, hide_index=True)

    st.subheader("3 · Course roadmap (most → least relevant)")
    for i, c in enumerate(plan["course_roadmap"], 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {c['course_code']} — {c['course_title']}** "
                        f"(relevance {c['relevance_score']}, prereq depth {c['prereq_depth']}, "
                        f"credits {c['credits']})")
            st.write("Closes: " + ", ".join(f"`{x}`" for x in c["covers"][:8]))

    st.subheader("4 · Personalized study plan (concept learning order)")
    sp = plan["study_plan"]
    st.caption(f"Level: **{sp['study_level']}** · Targets: "
               + ", ".join(sp["target_jobs"]))
    p1, p2, p3 = st.columns(3)
    for col, key in ((p1, "phase_1"), (p2, "phase_2"), (p3, "phase_3")):
        with col:
            st.markdown(f"**{sp['pacing'][key]}**")
            for it in sp["phases"][key][:8]:
                mark = "✅" if it["already_grounded"] else "▫️"
                col.write(f"{mark} {it['concept']}  \n"
                          f"&nbsp;&nbsp;<small>imp {it['importance']} · demand "
                          f"{it['market_demand']}</small>", unsafe_allow_html=True)

    st.subheader("5 · AI assistant narrative")
    st.info(plan["ai_narrative"])
    st.download_button("Download full plan JSON", json.dumps(plan, indent=2),
                       file_name="career_plan.json")


# ==================================================== page: knowledge map
def page_map():
    st.title("🕸 Knowledge Map")
    st.caption("Jingbo's part — the full node/edge map of concepts, skills, courses, "
               "certificates, jobs and industries. Hover any node for details; "
               "colors encode node type, edge width encodes standardized weight.")

    # legend
    cols = st.columns(len(TYPE_COLOR))
    for col, (t, c) in zip(cols, TYPE_COLOR.items()):
        col.markdown(f"<span style='color:{c}'>⬤</span> {t}", unsafe_allow_html=True)

    tab2d, tab3d, tabemb, tabdoc = st.tabs(
        ["2D interactive map", "3D map (t-SNE layout)", "Embedding space (2D)",
         "Embedding & weight design"])

    with tab2d:
        fp = FIGS / "knowledge_map.html"
        if fp.exists():
            components.html(fp.read_text(), height=760, scrolling=False)
        else:
            st.warning("knowledge_map.html not found under assets/figures.")
        st.caption("Backbone graph (440 nodes / 1,454 edges): the 3,088 posting nodes are "
                   "aggregated into per-node `demand` and job→concept/skill `demanded_with` "
                   "edges so the map stays readable. Node size ∝ log(1+posting demand); "
                   "edge width ∝ standardized weight w_norm.")

    with tab3d:
        fp = FIGS / "knowledge_map_3d.html"
        if fp.exists():
            components.html(fp.read_text(), height=760, scrolling=False)
        else:
            st.warning("knowledge_map_3d.html not found.")
        st.caption("3D t-SNE of the node embeddings — rotate/zoom with the mouse; "
                   "hover shows label, type and demand.")

    with tabemb:
        fp = FIGS / "embedding_2d.html"
        if fp.exists():
            components.html(fp.read_text(), height=720, scrolling=False)
        else:
            st.warning("embedding_2d.html not found.")
        st.caption("2D t-SNE scatter of the semantic embedding space: nodes of the same "
                   "type/domain cluster together, confirming the embeddings carry "
                   "semantic structure usable by the GNN/GCN engines.")

    with tabdoc:
        st.markdown("""
### Embedding (semantic vector) design
Every node carries a **semantic text** assembled from its attributes
(e.g. a course = *title + level + programs + taught concepts/skills*; a posting =
*title + required skills + concepts*). Three interchangeable encoder backends:

| Backend | Vector | When |
|---|---|---|
| **TF-IDF + SVD** (shipped, `features.csv`) | 128-d, L2-normalized | offline default — deterministic, no API |
| Sentence-transformer (e.g. `all-MiniLM-L6-v2`) | 384-d | local GPU/CPU semantic upgrade |
| LLM embedding API (e.g. `text-embedding-v3` / OpenAI) | 1024/1536-d | best quality, needs a key |

Downstream, the pre-trained **2-layer GCN** (`H = Â·ReLU(Â·X·W₁)·W₂`, link-reconstruction
objective, 64→32 dims) mixes these text features with graph structure, so the final
node vector encodes *both* what a node says and where it sits in the graph.

### Edge weights & standardization (needed for ML on the graph)
| Relation | Raw weight | Standardized `w_norm` |
|---|---|---|
| course —teaches→ concept/skill | emphasis 1–3 (ordinal) | `w/3` → (0,1] |
| course —similar_to→ course | cosine similarity | already (0,1], kept |
| concept —required_by→ job | importance 1–3 | `w/3` |
| posting —requires→ skill/concept | existence | `1.0` |
| concept —tested_in→ certificate | coverage 1–3 | `w/3` |
| job —demanded_with→ concept/skill (aggregated) | posting count | `log1p(c)/log1p(max)` |

**Why standardize?** GCN/GNN message passing sums neighbor features scaled by edge
weight — mixing raw scales (counts up to hundreds vs ordinals 1–3) would let posting
counts drown out curriculum signals; mapping everything to (0,1] makes the normalized
adjacency Â well-conditioned.

### What to predict for *future* nodes/edges (link & node prediction)
| Target | Needed? | How |
|---|---|---|
| New edge existence (e.g. new posting → skills) | ✅ core task | GCN link score σ(zᵤ·zᵥ) |
| Edge weight (importance 1–3) | ✅ useful | regression head on [zᵤ‖zᵥ] |
| Node type / domain / tier | ✅ cheap | softmax head on zᵥ |
| *All* raw node attributes (title text, credits, …) | ❌ not needed | metadata, not learned — supplied at ingestion |

i.e. we predict the **structural dimensions** (links, weights, categorical labels) and
treat free-text attributes as inputs, not outputs.
""")
        doc = ASSETS / "models_design_details.md"
        if doc.exists():
            with st.expander("Full design document (models_design_details.md)"):
                st.markdown(doc.read_text())


# ================================================= page: network analysis
def page_network():
    st.title("📈 Network Analysis")
    st.caption("Centrality, diameter and skill-demand analytics on the knowledge graph "
               "(standardized weights; distance = 1/w_norm for path-based measures)")

    cached = load_cache("network_analysis.json")
    if cached:
        stats, cen, dia, radar = (cached["stats"], cached["centrality"],
                                  cached["diameter"], cached["radar"])
    else:
        na = get_analyzer()
        stats, cen, dia, radar = (na.get_graph_stats(), na.compute_centrality(),
                                  na.diameter_analysis(), na.radar_data())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Backbone nodes", stats["backbone_nodes"])
    c2.metric("Backbone edges", stats["backbone_edges"])
    c3.metric("Diameter (LCC)", dia["diameter"])
    c4.metric("Avg shortest path", dia["average_shortest_path"])

    st.subheader("Centrality — who matters, and in what sense?")
    import plotly.express as px
    tabs = st.tabs(["Degree", "PageRank", "Betweenness", "Closeness"])
    for tab, key in zip(tabs, ["degree", "pagerank", "betweenness", "closeness"]):
        with tab:
            df = pd.DataFrame(cen["tables"][key])
            df["color"] = df["type"].map(TYPE_COLOR).fillna("#888")
            fig = px.bar(df, x="score", y="label", orientation="h", color="type",
                         color_discrete_map=TYPE_COLOR, height=380)
            fig.update_layout(yaxis={"categoryorder": "total ascending"},
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.info(cen["interpretations"][key])
    st.caption("⚠ " + cen["interpretations"]["caveat"])

    st.subheader("Diameter & small-world structure")
    st.write(dia["interpretation"])
    cA, cB = st.columns(2)
    with cA:
        st.markdown("**Center nodes** (most reachable)")
        st.dataframe(pd.DataFrame(dia["center_nodes"]), hide_index=True,
                     use_container_width=True)
    with cB:
        st.markdown("**Periphery nodes** (most specialized)")
        st.dataframe(pd.DataFrame(dia["periphery_nodes"]), hide_index=True,
                     use_container_width=True)

    st.subheader("Skill demand across industries — radar plots")
    import plotly.graph_objects as go
    radars = radar["radars"]
    ncol = 4
    for row_start in range(0, len(radars), ncol):
        cols = st.columns(ncol)
        for col, r in zip(cols, radars[row_start:row_start + ncol]):
            with col:
                fig = go.Figure(go.Scatterpolar(
                    r=r["values"] + r["values"][:1],
                    theta=r["axes"] + r["axes"][:1],
                    fill="toself", name=r["skill"]))
                fig.update_layout(title=dict(
                    text=f"{r['skill']}<br><sup>{r['total_postings']} postings · "
                         f"{r['courses_teaching']} courses</sup>", font=dict(size=13)),
                    polar=dict(radialaxis=dict(showticklabels=False)),
                    showlegend=False, height=300,
                    margin=dict(l=30, r=30, t=60, b=20))
                st.plotly_chart(fig, use_container_width=True)
    st.caption(radar["note"])

    st.subheader("Curriculum gaps — demanded by the market, thin in the curriculum")
    st.dataframe(pd.DataFrame(radar["curriculum_gaps"]), hide_index=True,
                 use_container_width=True)


# ================================================ page: model evaluation
def page_eval():
    st.title("🏁 Model Evaluation")
    st.caption("Each engine vs the KNN baseline and reference systems on the simulated "
               "cohort (Xieqing Yu + 9 simulated HKU CDS students)")

    cached = load_cache("evaluation.json")
    if cached is None:
        be = get_backend()
        from backend.analysis.evaluation import Evaluator
        ev = Evaluator(be["rs"], be["dl"])
        with st.spinner("Evaluating all methods on the cohort…"):
            cached = ev.evaluate(ev.load_simulated_students(), k=5)

    summary = cached["summary"]
    df = pd.DataFrame(summary).T.reset_index().rename(columns={"index": "method"})
    df["method_label"] = df["method"].map(METHOD_LABEL)

    import plotly.express as px
    metrics = ["auc", "f1@5", "precision@5", "recall@5", "ndcg@5"]
    melted = df.melt(id_vars=["method_label"], value_vars=metrics,
                     var_name="metric", value_name="value")
    fig = px.bar(melted, x="metric", y="value", color="method_label", barmode="group",
                 height=440, labels={"value": "score", "metric": ""})
    fig.update_layout(legend=dict(orientation="h", y=-0.18),
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    show = df[["method_label"] + metrics + ["auc_lift_vs_baseline"]].rename(
        columns={"method_label": "Method", "auc_lift_vs_baseline": "AUC lift vs KNN"})
    st.dataframe(show, hide_index=True, use_container_width=True)

    st.markdown("#### Reading the numbers")
    st.markdown("""
- **All three engines clearly beat the references**: the popularity ranker (a proxy for
  what a generic online job board surfaces) reaches AUC ≈ 0.71 and P@5 ≈ 0.16, and the
  random floor sits at AUC ≈ 0.48 — versus **AUC ≈ 0.77–0.78** and up to **P@5 ≈ 0.58**
  for our engines.
- **KNN wins on ranking metrics** here because the proxy relevance labels are built
  from skill overlap — the very signal KNN optimizes; this is a known label-leakage
  advantage for the baseline, not proof it generalizes best.
- **GCN attains the best F1@5** (recall-friendly): graph structure surfaces relevant
  postings that share *no* literal skill string with the resume.
- The **LLM-GNN** engine trades a little proxy-metric accuracy for semantic
  robustness and per-recommendation explainability (attention weights over the
  posting's skill/concept neighborhood).
""")
    with st.expander("Evaluation protocol & comparison with online systems"):
        st.write(cached["protocol"])
        st.write(cached["online_system_context"])


# ---------------------------------------------------------------- router
PAGES = {
    "🏠 Home": page_home,
    "📄 Resume Recognition": page_resume,
    "🎯 Job Recommendation": page_recommend,
    "📚 Learning Section": page_learning,
    "🧭 Career Planning": page_career,
    "🕸 Knowledge Map": page_map,
    "📈 Network Analysis": page_network,
    "🏁 Model Evaluation": page_eval,
}

with st.sidebar:
    st.markdown("## HKU CDS Career Intelligence")
    choice = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()
    st.caption("STAT8306 group project — knowledge-graph job recommender.\n\n"
               "Set `DASHSCOPE_API_KEY` (Qwen) or `OPENAI_API_KEY` to enable "
               "LLM-enhanced extraction, grounding and the AI study-plan assistant; "
               "the app degrades gracefully to offline mode without keys.")

PAGES[choice]()
