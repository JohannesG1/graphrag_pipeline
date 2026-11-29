# GraphRAG for Multi-Entity Multi-Document Question Answering

**Master's thesis repository:** *Development and Evaluation of a Pipeline for the Automated Construction of Knowledge Graphs for RAG in Multi-Entity Multi-Document Question Answering* (M.Sc. Computer Science, specialisation Software Engineering for Distributed Systems, Johannes Gill, 2026).

Questions whose answer connects facts from several documents are hard for single-step vector search, because the entity that links the documents is often not named in the question. This repository builds knowledge graphs from unstructured text automatically and compares two graph retrievers, **LightRAG** and **HippoRAG 2**, with a vector RAG baseline. The evaluation covers all **7,405 questions of the HotpotQA validation split** (distractor setting, shared corpus of 66,635 paragraphs) and the **user manual of an ERP software** with 1,200 synthetic questions.

| Setting (k = 5 retrieved chunks, with LLM reranking) | LLM-judge accuracy | Token F1 |
| --- | ---: | ---: |
| Vector RAG baseline, HotpotQA | 77.2 % | 0.673 |
| HippoRAG 2, improved pipeline (V2), HotpotQA | 84.3 % | 0.738 |
| HippoRAG 2 + ontology overlay ("unified"), HotpotQA | **85.5 %** | **0.749** |
| Vector RAG baseline, ERP manual (fully correct answers) | 18.9 % | – |
| HippoRAG 2, ERP manual (fully correct answers) | **38.5 %** | – |

On HotpotQA the gain comes from **bridge questions**: +10.0 percentage points over the reranked baseline, against +1.4 pp on comparison questions. Differences between development stages were checked with paired exact McNemar tests, Holm-corrected over 26 comparisons. Read the numbers together with the [critical points](#critical-points-and-limitations) below. The [agentic components](#agentic-components) section shows where LLMs plan and verify inside the pipeline.

> [!NOTE]
> Benchmark outputs, Neo4j/Chroma snapshots and the ERP source documents are not part of this repository (see `.gitignore`). All LLM and embedding endpoints are configured through environment variables; no credentials are committed.

## Research questions

1. How can a knowledge graph be built dynamically from unstructured text?
   - How can entities and relations be extracted, and how can the extraction be improved?
   - How do different ontologies affect the pipeline?
   - How can the pipeline be improved incrementally?
2. How does a dynamically built GraphRAG perform compared to vector-based RAG on multi-entity multi-document QA?
3. How well does the pipeline transfer to a real enterprise domain (ERP user manual), and which domain-specific adaptations are needed?

## What I built

```mermaid
flowchart LR
    DOCS["Text corpus<br/>HotpotQA · ERP manual"] --> EX["LLM extraction<br/>entities → relations → gleaning"]
    EX --> KG[("Shared Neo4j graph<br/>chunks · entities · relations<br/>+ embeddings")]
    ONT["Ontology profiles<br/>own · small · YAGO · DBpedia"] --> OV["Ontology overlay<br/>classes + typed edges"]
    KG --> OV
    Q["Question"] --> VR["Vector RAG<br/>(Chroma)"]
    Q --> LR["LightRAG"]
    Q --> HR["HippoRAG 2<br/>Personalized PageRank"]
    OV --> LR
    OV --> HR
    VR --> RR["LLM reranker<br/>(optional, same for all)"]
    LR --> RR
    HR --> RR
    RR --> GEN["Answer generation<br/>same prompt for all"]
    GEN --> EV["Evaluation<br/>retrieval recall · F1 · LLM judge"]
```

| Part | What it does | Code |
| --- | --- | --- |
| **Indexing pipeline** | Chunks the corpus, extracts entities, relations and descriptions with an LLM and links each statement to its source chunk. Entities with the same normalised name become one node in Neo4j, so all retrievers share one index. Version 2 extracts entities and relations in separate steps and adds a gleaning pass for missed statements: +22.6 % entities, +40.4 % relations, isolated entities down from 1,958 to 460. | [lightRag/indexing.py](graphRagPipeline/core/application/lightRag/indexing.py) · [twoStepGraphCreation.py](graphRagPipeline/core/application/lightRag/twoStepGraphCreation.py) |
| **LightRAG** | Own implementation on the shared Neo4j graph: keyword-based local search over entities and global search over relations, followed by source chunks. | [lightRag/retrieval.py](graphRagPipeline/core/application/lightRag/retrieval.py) |
| **HippoRAG 2** | Own implementation: query-to-fact matching, LLM recognition-memory filter, seeded Personalized PageRank over entity and passage nodes. | [hippoRag2Retrieval/](graphRagPipeline/core/application/hippoRag2Retrieval/) |
| **Reranker** | One optional LLM reranker scores the top 4k candidates (at most 20) for every method, so all pipelines share the same last selection step. | [lightRag/reranking.py](graphRagPipeline/core/application/lightRag/reranking.py) · [vector reranker](bench/vector_rag/app/reranker/reranker.py) |
| **Ontology overlay** | Annotates the openly extracted graph with classes and typed, domain/range-checked edges. Native edges stay in place, so statements outside the schema remain reachable. | [ontologyOverlayIndexing/](graphRagPipeline/core/application/ontologyOverlayIndexing/) · [ontology profiles](graphRagPipeline/core/application/Indexing_onthologie/) |
| **Ontology-guided retrieval** | Typed query expansion, a predicted *path prior* (question type → typed path from an anchor entity), signature-based edge weights in the PageRank walk and an answer-type gate. The "unified" HippoRAG 2 combines prior, weights and gate on one PPR run. | [indexingTyped/](graphRagPipeline/core/application/indexingTyped/) · [UnifiedOntologyRetriever.py](graphRagPipeline/core/application/indexingTyped/UnifiedOntologyRetriever.py) · [path prior](graphRagPipeline/core/application/lightragOntPriorRetrieval/) |
| **ERP transfer** | Splits tables into rows that keep column names and section context, adapts extraction prompts and ontology to the domain and generates 1,200 evaluation questions with 1–4 evidence passages each (Ragas plus an LLM evidence check). | [mach/](graphRagPipeline/core/application/mach/) · [qa_dataset_generator/](qa_dataset_generator/) |
| **Evaluation framework** | Same questions, corpus, model and answer prompt for every pipeline. Measures retrieval recall against gold paragraphs, token F1 and an LLM judge, plus input tokens per question. | [bench/graph_rag](bench/graph_rag/) · [bench/vector_rag](bench/vector_rag/app/) · [bench/bench_mach_context](bench/bench_mach_context/) |
| **Judge validation** | Checks the LLM judge against a second model and author decisions on stratified samples (300 HotpotQA answers, 263 ERP answers). | [judge_validierung_v3/](judge_validierung_v3/) |

All LLM steps (extraction, reranking, answer generation, judging) use **gemma4-31b**. All embeddings use **qwen3-embedding-4b**.

## Agentic components

The pipeline is a fixed retrieval workflow, not an autonomous agent. Inside that workflow, LLMs make planning and filtering decisions that Python validates, executes and can fall back from. One component closes a real plan → retrieve → verify loop, and the evaluation itself used an orchestrating agent with sub-agents.

| Component | Pattern | Status | Code |
| --- | --- | --- | --- |
| **Ontology path prior** | LLM classifies the question and plans a typed path once; Python validates it against the ontology, walks the graph and falls back at every stage | Evaluated on HotpotQA and the ERP manual | [lightragOntPriorRetrieval/](graphRagPipeline/core/application/lightragOntPriorRetrieval/) |
| **Unified HippoRAG 2** | One set of LLM predictions (question type, answer type, path plan) steers the restart vector, the edge weights and the result gate of a single PageRank run | Evaluated, best HotpotQA result (85.5 %) | [UnifiedOntologyRetriever.py](graphRagPipeline/core/application/indexingTyped/UnifiedOntologyRetriever.py) |
| **Recognition memory** | LLM filters candidate facts before they seed the graph walk; an empty selection keeps all candidates | Evaluated as part of HippoRAG 2 | [recognition_memory.py](graphRagPipeline/core/application/hippoRag2Retrieval/recognition_memory.py) |
| **Ontology-guided IRCoT** | Plans sub-questions, retrieves per step, checks quotes verbatim and with an LLM, answers only from verified steps or abstains | Implemented, not yet evaluated | [OntologyIrCotAnswerGenerator.py](bench/bench_mach_context/OntologyIrCotAnswerGenerator.py) |
| **Judge validation with sub-agents** | An orchestrating agent distributes blind second ratings to 49 sub-agents; disagreements go to a human | Used for the thesis; the agent ran in Claude Code, only the sampling script is in this repository | [judge_validierung_v3/](judge_validierung_v3/) |

### LLM plans, code executes: the ontology path prior

![The ontology path prior. An LLM classifies the question and plans a typed path such as Inception (Film) → directed_by → Person → born_in → City. Python finds the anchor, checks its type, follows only matching typed edges for at most two steps and adds the reached entities as extra PageRank seeds with weight 0.1. Every failing stage falls back to the native seeds. On the first 1,000 HotpotQA questions the prior was active for 256; there the judge score rose from 78.5 % to 86.3 %.](docs/agentic-path-prior.svg)

The LLM never touches the graph directly. Its plan is checked against the ontology, and Python only follows edges whose predicate, direction and target type match. Because a plan that cannot be executed simply falls back to native retrieval, a wrong plan costs little. The breakdown also shows the limit of this design: the prior only helps when a complete path exists, which was the case for about a quarter of the questions.

### Plan, retrieve, verify: ontology-guided IRCoT

![An evidence loop for ERP questions. An LLM splits the question into one or two typed sub-questions. For each, an LLM answers with a literal quote, Python checks the quote occurs verbatim in the sources and an LLM checks whether the quote carries the answer. Otherwise Python builds a search query from sub-question, relation label and target type, calls the retriever once and tries again. The final answer uses only verified steps and abstains if nothing is verified.](docs/agentic-evidence-loop.svg)

This is the most agent-like part of the repository: a multi-step loop with a tool call (the retriever), intermediate state (verified steps and their quotes) and an explicit abstain option. Each LLM claim is guarded twice, once by a deterministic verbatim check and once by a separate yes/no verification. The thesis names IRCoT-style retrieval as the next step for bridge questions and for instructions with prerequisites; this generator is the prepared implementation and still needs a benchmark run.

### Agents in the evaluation

```mermaid
flowchart LR
    S["Stratified sample<br/>300 HotpotQA answers"] --> O["Orchestrating agent<br/>(Claude Code)"]
    O --> A1["Sub-agent 1<br/>≤ 10 cases"]
    O --> A2["…"]
    O --> A3["Sub-agent 49<br/>≤ 10 cases"]
    A1 --> C{"Same verdict as<br/>gemma4-31b judge?"}
    A2 --> C
    A3 --> C
    C -- "yes (264)" --> R["Reference label"]
    C -- "no (36)" --> H["Author decides,<br/>blind to the source"]
    H --> R
    R --> M["Judge agreement<br/>97.3–97.7 %"]
```

The sub-agents saw neither the judge's verdict, the F1 score nor the method. Since Claude Code does not expose its inference parameters, these second ratings cannot be reproduced exactly.

## Key takeaways

1. **A graph helps where single-step vector search structurally fails.** The advantage appears almost entirely on bridge questions, where an intermediate entity that is not named in the question connects two documents. On comparison questions, vector RAG and graph RAG are close.
2. **How the graph is used matters more than how big it is.** The improved extraction produced a much denser graph. HippoRAG 2 gained (F1 0.707 → 0.738 at k = 5 with reranking), while LightRAG stayed at its previous level on the same graph.
3. **A reranked baseline is the fair reference.** Vector RAG with reranking and 5 passages (F1 0.673) beats vector RAG without reranking and 10 passages (0.630). Any graph gain has to be measured against this stronger baseline, not the naive one.
4. **An ontology works best as an overlay, not as a filter.** Only 73 % of native relations received a typed edge, so a purely typed search would lose connections. Typed query expansion changed retrieval measurably; answer-type hints in the generator context did not.
5. **No ontology profile wins everywhere.** Profiles with fewer predicates completed more planned paths (43.3 % for the small ontology vs. 21.1 % for DBpedia), but a higher path rate did not consistently lead to better answers.
6. **In a real domain, data preparation can dominate.** On the ERP manual, the graph pipelines roughly doubled the share of fully correct answers. Most of the gap comes from table questions, where the graph index also received row-wise table chunks.
7. **A better benchmark score is not production readiness.** Even the best ERP configuration answers fewer than 40 % of the questions fully correctly. For instructions with prerequisites and exceptions, that is not enough for an expert assistant.

## Critical points and limitations

> [!IMPORTANT]
> The results compare **complete pipelines**, not isolated components.

- **Several changes at once.** Between development stages, extraction, retrieval and answer context changed together. The gain of the improved HippoRAG 2 cannot be attributed to a single component.
- **Unequal context budgets.** The same *k* does not mean the same amount of information. At k = 5 without reranking, the generator receives about 800 input tokens with vector RAG, about 5,100 with LightRAG and about 7,600 with HippoRAG 2 (V2), because the graph methods add entity and relation descriptions.
- **No held-out test set.** Pipeline, prompts and parameters were developed on the first 1,000 questions of the same validation split that is reported. A run without retrieval context, to estimate the model's prior knowledge, is also missing.
- **Same model as generator and judge.** gemma4-31b both answers and judges. The judge check covers only two HotpotQA configurations without reranking (97.3–97.7 % agreement); reranked runs and ontology variants were not checked. Reference labels come from the agreement of two LLMs plus author decisions, not from independent human annotation.
- **Single runs.** The McNemar tests compare the existing runs, not the variance across repeated executions. Some runs evaluated slightly different numbers of questions (for example 7,394 vs. 7,405).
- **Ontology effect not isolated.** Each ontology profile was evaluated on a separately indexed graph, and a native HippoRAG 2 run with reranking on the overlay index is missing. The +1.4 pp of the unified variant (same graph, without reranking) measures the combined ontology-guided retrieval, not the schema alone.
- **Entity resolution.** Merging by normalised name keeps aliases apart and can merge different entities that share a name. Changed or deleted source documents were not examined.
- **ERP benchmark.** Questions and reference answers are synthetic. 668 of the 1,200 questions rely on tables only, and just 416 connect several documents. A second rater judged 10.1–10.6 pp fewer answers correct (agreement 70–79 %), although the gap between the methods stayed at about 19 pp. Vector RAG did not receive the row-wise table chunks, so the share of the gain that comes from graph search is open. The result says nothing yet about the existing production chatbot.
- **Scope of the comparison.** The baseline is single-step dense retrieval. Whether iterative text retrieval such as IRCoT would close the gap on bridge questions was not tested.

## Repository map

The thesis evaluates a subset of the code. Several retrievers were explored along the way and are kept for traceability.

| Folder | Content | Role in the thesis |
| --- | --- | --- |
| [`graphRagPipeline/core`](graphRagPipeline/core/) | FastAPI service with indexing and all retrievers ([`Main.py`](graphRagPipeline/core/application/Main.py)) | Core of the work |
| ↳ `lightRag`, `hippoRag2Retrieval`, `ontologyOverlayIndexing`, `indexingTyped`, `lightragOntPriorRetrieval`, `Indexing_onthologie` | Indexing V1/V2, LightRAG, HippoRAG 2, ontology overlay, typed and unified retrieval, ontology profiles | Evaluated |
| ↳ `mach` | ERP manual: AsciiDoc and table processing, domain ontology, ERP endpoints | Evaluated (chapter 7) |
| ↳ `hippoRag2Ogr*`, `lightRagOgr*`, `pathRag*`, `qasa*`, `hybrid_kg`, `indexingStrictTyped`, `ontologyRag` | Earlier ontology-retrieval iterations, PathRAG, Query Aware Spreading Activation, strict schema-filtered indexing, an evidence-based manual RAG | Exploratory, not part of the final comparison |
| ↳ `nerBenchmark`, [`lab`](graphRagPipeline/core/lab/) | Entity-typing benchmark; offline test bench that replays recorded LLM outputs on a frozen question subset | Development tools |
| [`bench/`](bench/) | Benchmark runners for graph RAG and vector RAG on HotpotQA (plus 2WikiMultiHopQA runners) and for the ERP manual | Evaluation |
| [`database/`](database/) | Neo4j image with APOC, graph and Chroma seeders | Infrastructure |
| [`qa_dataset_generator/`](qa_dataset_generator/) | Synthetic question generation for the ERP manual | Evaluation data |
| [`judge_validierung_v3/`](judge_validierung_v3/) | Stratified sampling for the judge check | Evaluation |
| [`ontologyLearning/`](ontologyLearning/) | Stand-alone service that learns a domain ontology (Turtle) from documents | Side project, not evaluated |
| [`tools/`](tools/) | Graph statistics, token usage reports, corpus preparation | Analysis |
| [`docs/`](docs/) | Figures used in this README | Documentation |

About 500 Python files, about 120 of them test modules.

## Running the pipeline

The services expect an OpenAI-compatible chat endpoint and an embeddings endpoint:

```powershell
$env:LLM_PROVIDER = "openai_compatible"
$env:LLM_API_BASE = "https://your-llm-server.example/v1"
$env:LLM_API_KEY = "..."
$env:LLM_MODEL = "gemma4-31b"
$env:EMBEDDING_API_URL = "https://your-llm-server.example/v1/embeddings"
$env:EMBEDDING_MODEL = "qwen3-embedding-4b"
$env:EMBEDDING_DIMENSIONS = "2560"
```

1. **Graph database:** build and start Neo4j 5.26 with APOC from [`database/graphdb`](database/graphdb/). Its README describes isolated instances per index variant.
2. **Core service:** `uvicorn Main:app --app-dir graphRagPipeline/core/application --port 8000`, or the [Dockerfile](graphRagPipeline/core/dockerfile). See the [core README](graphRagPipeline/core/README.md) for cache warm-up and configuration.
3. **Index HotpotQA:** run the graph seeder in [`database/graphdb/seeder`](database/graphdb/seeder/) against the chosen indexing endpoint (for example `/lightRag/index` or `/ontologyOverlay/index`), and the Chroma seeder for the vector baseline.
4. **Benchmark:** choose retrievers, *k* values and the ontology in [`bench/graph_rag/run_hotpotqa.py`](bench/graph_rag/run_hotpotqa.py) or [`bench/vector_rag/app/run_hotpotqa.py`](bench/vector_rag/app/run_hotpotqa.py). The ERP benchmark lives in [`bench/bench_mach_context/Main.py`](bench/bench_mach_context/Main.py).

Full indexing of the HotpotQA corpus needs an LLM call per chunk and several extraction steps per version, so plan for a capable LLM endpoint.

## Tech stack

Python 3.11, FastAPI, Neo4j 5.26 + APOC, ChromaDB, NetworkX/SciPy (Personalized PageRank), DSPy, Ragas, Hugging Face `datasets`, Docker, unittest. Models: gemma4-31b, qwen3-embedding-4b.

## Next steps named in the thesis

- Evaluate on unseen questions and further corpora; add a run without retrieval context.
- Give vector RAG the same table-row chunks and a matched context budget; ablate entity and relation descriptions.
- Annotate one extracted graph with different ontologies to isolate the effect of the schema; restrict the path planner to predicates that actually exist and try several anchors.
- Improve alias detection and entity disambiguation; trace every statement back to its source version for changing documents.
- Pilot the ERP setting with real user questions, expert-checked reference answers and separate cost measurements.
