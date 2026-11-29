# NER benchmark on WikiNER

Benchmarks the core's entity extractors against a subset of the English
[WikiNER](https://github.com/kata-ai/wikiner) corpus (Nothman et al., 2013 -
Wikipedia hyperlinks + DBpedia categories, silver-standard, label scheme
PER/ORG/LOC/MISC), loaded via the `mnaguib/WikiNER` mirror on Hugging Face.
Two independent scripts share the same loader and metrics:

- `runWikiNerBenchmark.py` - the plain NER extractors (`steps/tripletExtraction/
  namedEntityRecognition/`): local models, fast, no LLM calls.
- `runTypedOntologyBenchmark.py` - the ontology-constrained typed extractors
  (`Indexing_onthologie.extraction.OntologyGraphCreator` and
  `indexingTyped.twoStepTypedIndexing.TwoStepOntologyGraphCreator`): one LLM
  call per sentence (plus gleaning/repair), far slower and costlier.

## Usage

```powershell
cd graphRagPipeline\core\application
..\..\..\.venv\Scripts\python.exe nerBenchmark\runWikiNerBenchmark.py --amount 200 --split test
..\..\..\.venv\Scripts\python.exe nerBenchmark\runTypedOntologyBenchmark.py --amount 30 --split test --dump-predictions
```

`--amount` is the subset size `x` (number of WikiNER sentences); `--amount 0`
loads the full split. For `runWikiNerBenchmark.py`, edit the `extractors` dict
in `__main__` to choose which core classes/model variants to compare - any
core class exposing `.extract(text) -> List[TextEntity]` works
(`BertEntityExtractor`, `GlinerEntityExtractor`, `SpaceyEntityExtractor`, the
DSPy-based LLM extractors in `extraction.py`, ...), wrapped in
`WikiNerCoarseAdapter`. `runTypedOntologyBenchmark.py` always runs both the
single-step and two-step typed extractors paired, matching how they are
compared elsewhere in the project; it needs the usual core `LLM_*`
environment variables set (see `application/README.md`).

## Metrics

Per extractor: precision/recall/F1 on normalized entity mentions (case-folded,
leading article and punctuation stripped, matched by exact string), following
the same normalization as `test/steps/ner/BenchNerPerformance.py`.
`typeAccuracyOnMatchedMentions` additionally scores type correctness
(PER/ORG/LOC/MISC) among the true-positive mentions, but only where the
extractor's own `entityType` already uses that scheme; it is `null` otherwise
(e.g. an unwrapped free-form LLM extractor).

Every extractor's native scheme is coarse-mapped down to WikiNER's PER/ORG/
LOC/MISC before scoring, via a small adapter, since none of the core's own
schemes are WikiNER's:

- `wikiNerTypeMapping.WikiNerCoarseAdapter` wraps the plain NER extractors.
  Their predictions use `objects.EntityType` (PERSON/ORGANIZATION/LOCATION/
  GPE/.../OTHER); `toWikiNerCoarseType` maps PERSON->PER, ORGANIZATION->ORG,
  LOCATION and GPE->LOC, everything else->MISC.
- `typedOntologyAdapter.TypedOntologyExtractorAdapter` wraps the typed
  ontology extractors. Their predictions use the Heavy Ontology's 56 classes;
  `toCoarseType` walks each entity's most specific resolvable class up its
  lineage to the `person`/`organization`/`place` roots, MISC otherwise. This
  only tests whether the ontology's typing is *directionally* correct at
  WikiNER's coarse granularity, not whether the fine-grained class (e.g.
  `athlete` vs. `politician`) is right - WikiNER's gold standard cannot
  answer that. Run `runTypedOntologyBenchmark.py --dump-predictions` to add a
  `predictions` field per extractor (sentence, gold entities, and each
  predicted entity's coarse type plus its raw `ontology_types`) for manual
  inspection of the fine typing; this is not scored automatically.

Both adapters return a lightweight `CoarsePrediction` (name/entityType/
description), not `objects.TextEntity` - PER/ORG/LOC/MISC and the ontology's
raw class keys aren't valid `objects.EntityType` values, so constructing a
`TextEntity` with them raises a pydantic `ValidationError`.

WikiNER's tags are flat (no B-/I- prefixes): a run of consecutive same-type
tokens is merged into one gold entity, so two adjacent entities of the same
type in the source text collapse into a single gold span. This is a property
of the corpus's annotation format, not of this loader.

The `mnaguib/WikiNER` mirror stores `ner_tags` as a plain int64 sequence
without `ClassLabel` metadata, so `wikiNerLoader.py` cannot always read the
tag names from `dataset.features`; it falls back to a hard-coded order taken
from the dataset card (`O, LOC, PER, MISC, ORG`) and raises immediately if any
tag id in the loaded rows falls outside that list, rather than silently
mislabeling entities.

**Fixed while wiring this up:** `BertNerExtractor.py`, `GlinerExtractor.py`
and `SpaceyExtractor.py` all constructed `TextEntity` with `entityType` values
("PER"/"ORG"/"LOC"/"MISC") that are not valid `objects.EntityType` members -
this raised a `ValidationError` on every predicted entity, i.e. these three
extractors could not run at all against the current `objects.py`. None of the
three are called anywhere outside their own files and `test/`, so this was
safe to fix directly: they now map onto the closest valid `EntityType` values
(PERSON/ORGANIZATION/LOCATION/OTHER) instead, preserving their existing
4-class coarse design.

## Output

Results are written to `results/results_<prefix>_<split>_n<amount>_<timestamp>.json`
(`<prefix>` is `wikiner_ner` or `wikiner_typed_ontology`), one file per run,
never overwritten (same convention as `bench/`'s `results_*.json` files). This
module is independent of `tools/build_experiment_log.py`, which only parses
the HotpotQA benchmark's result schema.

## Files

- `wikiNerLoader.py` - loads a WikiNER subset and converts it into
  sentence/gold-entity pairs (`WikiNerExample`).
- `metrics.py` - shared precision/recall/F1/type-accuracy computation and
  results-JSON writing, used by both run scripts.
- `wikiNerTypeMapping.py` - `CoarsePrediction`, `toWikiNerCoarseType`, and
  `WikiNerCoarseAdapter` for the plain NER extractors.
- `runWikiNerBenchmark.py` - CLI entry point for the plain NER extractors.
- `typedOntologyAdapter.py` - wraps the ontology-constrained typed extractors
  behind the same `.extract(text)` interface, with the class-lineage coarse
  mapping.
- `runTypedOntologyBenchmark.py` - CLI entry point for the typed ontology
  extractors (single-step and two-step, paired).
