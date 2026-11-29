import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from datasets import load_dataset

from hippoRag2Benchmark.HippoRag2Retriever import HippoRag2Retriever
from hippoRag2Ogr3Benchmark.HippoRag2Ogr3Retriever import HippoRag2Ogr3Retriever
from hippoRag2OgrBenchmark.HippoRag2OgrRetriever import HippoRag2OgrRetriever
from hippoRag2Ogr2Benchmark.HippoRag2Ogr2Retriever import HippoRag2Ogr2Retriever
from indexingTypedBenchmark import (
    HippoRag2AnswerTypeRetriever,
    HippoRag2PriorRetriever,
    HippoRag2SignatureWeightRetriever,
    LightRagAnswerTypeRetriever,
    LightRagPriorRetriever,
    LightRagTypedRetriever,
    LightRagUnifiedRetriever,
    QasaAnswerTypeRetriever, HippoRag2UnifiedRetriever, SignatureWeightConfig, AnswerTypeConfig,
    HippoRag2TypedRetriever,
)
from KgEval import HybridRunner, config_with_prompt_mode
from graphRagObjects import BenchmarkResult
from lightRag2Benchmark.LightRag2Retriever import LightRag2Retriever
from lightRagOffTheShelveBenchmark.LightRagRetriever import LightRagRetriever
from lightRagOgrBenchmark.LightRagOgrRetriever import LightRagOgrRetriever
from lightRagOgr2Benchmark.LightRagOgr2Retriever import LightRagOgr2Retriever
from pathRagBenchmark.PathRagRetriever import PathRagRetriever
from qasaBenchmark import QasaRetriever
from qasaOntologyBenchmark import QasaOntologyRetriever
from qasaOntologyFastBenchmark import QasaOntologyFastRetriever

MAX_WORKERS = 40  # int(os.getenv("BENCH_MAX_WORKERS", "8"))
LOG_FILENAME = "run.log"
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "results/reduced512/lightragVariants_full")
ONTOLOGY = "refined"  # small, refined, yago45 oder dbpedia; passend zum indexierten Graphen.
RETRIEVER_FACTORIES = [
    # lambda : HippoRag2UnifiedRetriever(ontology=ONTOLOGY, enable_rerank=False, prior_restart_weight=0.0, signature_weight_config=SignatureWeightConfig(mode="off"), answer_type_config=AnswerTypeConfig(enabled=False)),
    # lambda : HippoRag2UnifiedRetriever(ontology=ONTOLOGY, enable_rerank=False, prior_restart_weight=0.1),
    # lambda: HippoRag2UnifiedRetriever(ontology=ONTOLOGY, enable_rerank=True, prior_restart_weight=0.1),
    # HippoRAG-2-Kontrolllauf: typisierte Query-Expansion ohne ATFA.
    # lambda: HippoRag2TypedRetriever(enable_typed_query=True, enable_rerank=False),
    # lambda: HippoRag2Retriever(
    #     enable_rerank=False
    # ),
    # lambda: HippoRag2AnswerTypeRetriever(enable_typed_query=False, enable_rerank=False),
    # lambda: HippoRag2AnswerTypeRetriever(enable_typed_query=True, enable_rerank=False),
    # lambda: HippoRag2PriorRetriever(
    #     enable_rerank=False,
    #     prior_restart_weight=0.1,
    # ),
    # lambda: HippoRag2SignatureWeightRetriever(
    #     enable_rerank=False,
    #     enable_typed_query=True,
    # ),
    # lambda: HippoRag2Retriever(
    #     enable_rerank=True
    # ),
    # lambda: HippoRag2AnswerTypeRetriever(enable_typed_query=False, enable_rerank=True),
    # lambda: HippoRag2AnswerTypeRetriever(enable_typed_query=True, enable_rerank=True),
    # lambda: HippoRag2PriorRetriever(
    #     enable_rerank=True,
    #     prior_restart_weight=0.1,
    # ),
    # lambda: HippoRag2SignatureWeightRetriever(
    #     enable_rerank=True,
    #     enable_typed_query=True,
    # ),


    # lambda: HippoRag2TypedRetriever(enable_typed_query=False, enable_rerank=False),
    # # Kontrollzellen: derselbe typisierte Index ohne Query-Expansion.
    # lambda: LightRagTypedRetriever(enable_rerank=False, enable_typed_query=False),
    # lambda: LightRagTypedRetriever(enable_rerank=True, enable_typed_query=False),
    # lambda: LightRagTypedRetriever(enable_rerank=False, enable_typed_query=True),
    # lambda: LightRagTypedRetriever(enable_rerank=True, enable_typed_query=True),
    # # lambda: LightRagTypedRetriever(enable_rerank=False),
    # # lambda: LightRagTypedRetriever(enable_rerank=True),
    # lambda: LightRagPriorRetriever(enable_rerank=False),
    # lambda: LightRagPriorRetriever(enable_rerank=True),
    lambda: LightRagAnswerTypeRetriever(enable_typed_query=True, enable_rerank=False),
    lambda: LightRagAnswerTypeRetriever(enable_typed_query=True, enable_rerank=True),
    lambda: LightRagOgrRetriever(enable_rerank=False),
    lambda: LightRagOgrRetriever(enable_rerank=True),
    # lambda: LightRagUnifiedRetriever(ontology=ONTOLOGY, enable_rerank=False),
    # lambda: LightRagUnifiedRetriever(ontology=ONTOLOGY, enable_rerank=True),
    # lambda: LightRagUnifiedRetriever(ontology=ONTOLOGY, enable_rerank=True),

    # lambda: HippoRag2Retriever(
    #     enable_rerank=True,
    #     enable_triple_filter=True,
    #     top_k_entities=60,
    #     context_relations="matched",
    #     context_relation_limit=40,
    #     linking_top_k=5,
    #     top_k_seed_passages=200,
    #     passage_node_weight=0.05,
    #     passage_score_normalization="min_max",
    #     specificity_exponent=1.0,
    #     relation_edge_weight_mode="mention_count",
    #     passage_instruction="default",
    # ),
    # lambda: LightRagRetriever(enable_rerank=False),
    # lambda: LightRagRetriever(enable_rerank=True),
    # lambda: HippoRag2OgrRetriever(
    #     enable_rerank=False,
    #     enable_ontology_channel=True,
    # ),
    # lambda: HippoRag2Ogr2Retriever(
    #     enable_rerank=False,
    #     enable_ontology_channel=True,
    # ),
    # lambda: HippoRag2Ogr3Retriever(
    #     enable_rerank=False,
    #     enable_ontology_channel=True,
    # ),
    # lambda: HippoRag2PriorRetriever(
    #     enable_rerank=False,
    #     prior_restart_weight=0.1,
    # ),
    lambda: HippoRag2SignatureWeightRetriever(
        enable_rerank=False,
        enable_typed_query=True,
    ),
    # lambda: HippoRag2AnswerTypeRetriever(
    #     enable_rerank=False,
    #     enable_typed_query=True,
    # )
    # QASA-Varianten
    # lambda: QasaOntologyFastRetriever(
    #     enable_rerank=False,
    #     ontology_node_filter=False,
    #     ontology_edge_filter=False,
    # ),
    # lambda: QasaOntologyFastRetriever(
    #     enable_rerank=False,
    #     ontology_node_filter=True,
    #     ontology_edge_filter=False,
    # ),
    # lambda: QasaOntologyFastRetriever(
    #     enable_rerank=False,
    #     ontology_node_filter=False,
    #     ontology_edge_filter=True,
    # ),
    # lambda: QasaOntologyFastRetriever(
    #     enable_rerank=False,
    #     ontology_node_filter=True,
    #     ontology_edge_filter=True,
    # ),
    # lambda: QasaRetriever(
    #     enable_rerank=False,
    #     max_frontier_nodes=25,
    # ),
    # lambda: QasaOntologyRetriever(
    #     enable_rerank=False,
    #     max_frontier_nodes=25,
    #     ontology_mode="off",
    # ),
    # lambda: QasaOntologyRetriever(
    #     enable_rerank=False,
    #     max_frontier_nodes=25,
    #     ontology_mode="guided",
    # ),
    # lambda: QasaOntologyRetriever(
    #     enable_rerank=False,
    #     max_frontier_nodes=25,
    #     ontology_mode="permuted",
    # ),
    #
    # lambda: QasaAnswerTypeRetriever(
    #     enable_rerank=False,
    #     answer_type_config=AnswerTypeConfig(enabled=False),
    # ),
    # lambda: QasaAnswerTypeRetriever(
    #     enable_rerank=False,
    #     answer_type_config=AnswerTypeConfig(enable_selection=False),
    # ),
    # lambda: QasaAnswerTypeRetriever(
    #     enable_rerank=False,
    #     answer_type_config=AnswerTypeConfig(render_types=False),
    # ),
    # lambda: QasaAnswerTypeRetriever(
    #     enable_rerank=False,
    #     answer_type_config=AnswerTypeConfig(),
    # ),
]
MODELS = ["gemma4-31b"]
QUESTION_COUNTS = [7405]
K_VALUES = [2, 3, 5, 10] # , 3, 5, 10
VECTOR_PROMPT_MODES = [False]


def getFileName(sanitized_model_name, questions, time, k, config):
    return f"results_graphRag_k_{k}_config_{config}_model_{sanitized_model_name}_questions_{questions}_time_{time}.json"


def run_id():
    return os.getenv("BENCH_RUN_ID") or datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f")


def existing_result_path(output_dir, model, questions, k, config):
    """Ergebnisdatei derselben Zelle aus einem beliebigen frueheren Lauf.

    `getFileName` traegt den Zeitstempel des Laufs im Namen, deshalb traf die
    alte `os.path.exists`-Pruefung nur Zellen desselben Aufrufs: ein zweiter
    Start hat jede Zelle erneut gefahren, auch die schon fertigen. Hier wird
    der Zeitstempel als Platzhalter gesucht, alles andere - k, Konfiguration,
    Modell, Fragenzahl - muss exakt stimmen.
    """
    placeholder = "__RUNTIME__"
    name = getFileName(
        sanitized_model_name=model,
        questions=questions,
        time=placeholder,
        k=k,
        config=config,
    )
    pattern = glob.escape(name).replace(placeholder, "*")
    matches = sorted(glob.glob(os.path.join(output_dir, pattern)))
    return matches[-1] if matches else None


def result_count(filepath):
    """Zahl der Fragen in einer Ergebnisdatei, oder None wenn unlesbar."""
    try:
        with open(filepath, encoding="utf-8") as stream:
            return len(json.load(stream).get("results", []))
    except (OSError, ValueError):
        return None


class Tee:
    """stdout zusaetzlich in eine Datei - `kubectl logs` ueberlebt den Pod nicht."""

    def __init__(self, stream, logfile):
        self.stream = stream
        self.logfile = logfile

    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.logfile.flush()


def _run_question(runner, row, model, index, k):
    return runner.run(row=row, model=model, index=index, k=k)


def run_hotpotqa_evaluation(
        runner,
        model,
        questions,
        dataset,
        filepath,
        k,
        max_workers=MAX_WORKERS,
        label="",
):
    dataset = dataset.select(range(questions))
    prepare = getattr(getattr(runner, "retriever", None), "prepare", None)
    if callable(prepare):
        preparation = prepare()
        with open(f"{filepath}.preparation.json", "w", encoding="utf-8") as stream:
            json.dump(preparation, stream, ensure_ascii=False, indent=2)
    print(f"[{label}] starte {len(dataset)} Fragen")

    with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="hotpotqa",
    ) as executor:
        futures = [
            executor.submit(_run_question, runner, row, model, i, k)
            for i, row in enumerate(dataset)
        ]
        results = []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as error:
                print(f"[{label}] Frage übersprungen nach Fehler: {error}")

    if not results:
        print(f"[{label}] keine erfolgreichen Ergebnisse - Lauf übersprungen.")
        return None
    if len(results) < len(futures):
        print(f"[{label}] {len(futures) - len(results)} von {len(futures)} Fragen übersprungen.")

    benchmarkResult = BenchmarkResult.from_results(results)
    benchmarkResult.write_json(file_path=filepath)
    print(
        f"[{label}] fertig: retrievalRecall="
        f"{benchmarkResult.averages.retrievalRecall:.4f} "
        f"em={benchmarkResult.averages.em:.4f} "
        f"llmJudge={benchmarkResult.averages.llm_judge_accuracy:.4f} "
        f"-> {filepath}"
    )
    return benchmarkResult


def _check_unique(filepaths):
    duplicates = {path for path in filepaths if filepaths.count(path) > 1}
    if duplicates:
        raise ValueError(
            f"Sweep-Zellen mit identische Dateinamen: {sorted(duplicates)}"
        )


def _sweep_cells(
        retriever_factories,
        models,
        question_counts,
        k_values,
        vector_prompt_modes,
        run_time,
):
    for build_retriever in retriever_factories:
        for model in models:
            for questions in question_counts:
                for k in k_values:
                    for use_vector_prompt in vector_prompt_modes:
                        yield (
                            build_retriever,
                            model,
                            questions,
                            k,
                            use_vector_prompt,
                            run_time,
                        )


def run_sweep(cells, existing_for, run_cell, expected_questions=None, skip_existing=True):
    """Faehrt nur die Zellen, zu denen noch keine Ergebnisdatei existiert."""
    skipped = 0
    for number, cell in enumerate(cells, start=1):
        existing = existing_for(cell) if skip_existing else None
        if existing:
            skipped += 1
            count = result_count(existing)
            # Eine Zelle, die an Timeouts Fragen verloren hat, ist trotzdem gelaufen.
            short = (
                f" - nur {count} von {expected_questions} Fragen"
                if count is not None and expected_questions and count < expected_questions
                else ""
            )
            print(
                f"--- Zelle {number}/{len(cells)} liegt schon vor{short}: "
                f"{os.path.basename(existing)}"
            )
            continue
        print(f"--- Zelle {number}/{len(cells)}")
        try:
            run_cell(cell)
        except Exception as error:
            print(f"Sweep-Zelle fehlgeschlagen: {error}")
    if skipped:
        print(f"{skipped} von {len(cells)} Zellen uebersprungen, {len(cells) - skipped} gefahren.")


if __name__ == "__main__":
    try:
        dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

        retriever_factories = RETRIEVER_FACTORIES
        models = MODELS
        question_counts = QUESTION_COUNTS
        k_values = K_VALUES
        vector_prompt_modes = VECTOR_PROMPT_MODES

        output_dir = OUTPUT_DIR
        os.makedirs(output_dir, exist_ok=True)

        log_file = open(os.path.join(output_dir, LOG_FILENAME), "a", encoding="utf-8")
        sys.stdout = Tee(sys.stdout, log_file)
        sys.stderr = Tee(sys.stderr, log_file)

        run_time = run_id()

        cells = list(
            _sweep_cells(
                retriever_factories,
                models,
                question_counts,
                k_values,
                vector_prompt_modes,
                run_time,
            )
        )
        print(
            f"{len(cells)} Sweep-Zellen nacheinander, "
            f"max {MAX_WORKERS} Fragen gleichzeitig gegen die Core-API."
        )
        print(f"Lauf-ID {run_time}, Ergebnisse nach {output_dir}")


        def _filepath_for(cell):
            build_retriever, model, questions, k, use_vector_prompt, stamp = cell
            config = config_with_prompt_mode(
                build_retriever().getConfigInfo(), use_vector_prompt
            )
            return os.path.join(
                output_dir,
                getFileName(
                    k=k,
                    sanitized_model_name=model,
                    questions=questions,
                    time=stamp,
                    config=config,
                ),
            )


        def run_cell(cell):
            build_retriever, model, questions, k, use_vector_prompt, stamp = cell
            retriever = build_retriever()
            config = config_with_prompt_mode(
                retriever.getConfigInfo(), use_vector_prompt
            )
            filepath = _filepath_for(cell)
            label = f"{config} k={k} n={questions} {model}"
            return run_hotpotqa_evaluation(
                model=model,
                questions=questions,
                dataset=dataset,
                runner=HybridRunner(
                    retriever=retriever,
                    use_vector_prompt=use_vector_prompt,
                ),
                filepath=filepath,
                k=k,
                max_workers=MAX_WORKERS,
                label=label,
            )


        def _existing_for(cell):
            build_retriever, model, questions, k, use_vector_prompt, stamp = cell
            config = config_with_prompt_mode(
                build_retriever().getConfigInfo(), use_vector_prompt
            )
            return existing_result_path(output_dir, model, questions, k, config)


        _check_unique([_filepath_for(cell) for cell in cells])

        offen = [cell for cell in cells if _existing_for(cell) is None]
        print(f"{len(offen)} von {len(cells)} Zellen sind offen.")

        run_sweep(
            cells,
            _existing_for,
            run_cell,
            expected_questions=max(question_counts),
        )
    except Exception as e:
        print(f"Kritischer Fehler beim Setup: {e}")
