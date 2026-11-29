# MACH-Context-Benchmark

`Main.py` liest die validierten Fragen aus `src/questions.jsonl`. Die aktive
Retriever-Liste in `main()` wählt den Kontextpfad für `k=2/3/5/10`.
Die Prior-Variante und die drei HippoRAG-2-Varianten ohne Pfad-Prior sind dort mit
`enable_rerank=False` eingetragen, ebenso die vier isolierten LightRAG-Varianten.
Weitere verfügbare Adapter sind
Fast QASA, Unified HippoRAG 2, Unified LightRAG, Unified LightRAG parallel und
die beiden Pure-Graph-Retriever sowie die Chroma-Baseline.
`MachContextUnifiedLightRagRetriever` ruft
`/meinERP/unified/lightRag/retrieve` mit der ERP-Ontologie auf. Mit
`top_k_table_chunks=0` (Standard des Adapters) bleibt der separate
Tabellenvektorkanal für den Vergleich mit `MachContextPureLightRagRetriever`
aus; ein Wert bis 20 aktiviert ihn. Die Ausgabe landet im in `Main.py`
gewählten `output_dir`.
`MachContextParallelUnifiedLightRagRetriever` schickt denselben Request an
`/meinERP/unified/lightRag/parallel/retrieve`, wo Keyword-Analyse,
Typed-Query-Analyse und die Kette Fragetyp → Pfad-Prior gleichzeitig laufen.
Jeder MACH-Graph-Adapter nimmt `enable_rerank=True` oder `False` im Konstruktor
an und übergibt den Wert an den Core. Der Standard `True` erhält das bisherige
Verhalten. Der Chroma-Adapter `MachContextVectorRetriever` nimmt denselben
Schalter an; sein Standard ist `False`. Mit `True` lädt er `4 × top_k`
Kandidaten und sortiert höchstens 20 davon mit dem LightRAG-Prompt und dem
Modell `chat-fast`. Die Beispielkonfiguration in `Main.py` setzt dafür
`candidate_multiplier=4`, `max_candidates=20`, `max_characters_per_chunk=1600`
und `max_output_tokens=1024` wie die Core-Startskripte. Beispiel für die
Retriever-Liste in `Main.py`:

```python
MachContextFastQasaRetriever(enable_rerank=True),
MachContextPriorHippoRag2Retriever(enable_rerank=False),
MachContextSignatureWeightHippoRag2Retriever(enable_rerank=False),
MachContextTypedHippoRag2Retriever(enable_rerank=False),
MachContextTypedAnswerTypeHippoRag2Retriever(enable_rerank=False),
MachContextTypedLightRagRetriever(enable_rerank=False),
MachContextAnswerTypeLightRagRetriever(enable_rerank=False),
MachContextPriorLightRagRetriever(enable_rerank=False),
MachContextEvidenceFusionLightRagRetriever(enable_rerank=False),
MachContextPureLightRagRetriever(enable_rerank=False),
MachContextVectorRetriever(chromahost="localhost", chroma_port=7000,
                           collection="mach_bhb_reference", enable_rerank=True),
```

Dateiname und Ergebnis-JSON halten den Reranking-Status fest; An/Aus-Läufe
werden dadurch getrennt gespeichert.

Die Adapter in `OntologyHippoRag2Retriever.py` vergleichen typisierte Query,
ERP-Pfad-Prior, ERP-Signaturgewichtung und ERP-Antworttypsteuerung:

| Adapter | Endpunkt | Aktive Erweiterung |
| --- | --- | --- |
| `MachContextPriorHippoRag2Retriever` | `/meinERP/prior/hippoRag2/retrieve` | Nur Pfad-Prior, ohne Typed Query, Signaturgewichtung und ATFA |
| `MachContextSignatureWeightHippoRag2Retriever` | `/meinERP/signatureWeights/hippoRag2/retrieve` | Signaturgewichtung, typisierte Query aus |
| `MachContextTypedHippoRag2Retriever` | `/meinERP/typed/hippoRag2/retrieve` | Nur typisierte Query, ohne ATFA und Signaturgewichtung |
| `MachContextTypedAnswerTypeHippoRag2Retriever` | `/meinERP/answerType/hippoRag2/retrieve` | Typisierte Query und Antworttypsteuerung, keine Signaturgewichtung |

Nur `MachContextPriorHippoRag2Retriever` verwendet einen Pfad-Prior. Sein
Konstruktor akzeptiert `prior_restart_weight` mit Standard `0.1` im Bereich
`0` bis `1`; mit `0` entfallen auch die Vorhersageaufrufe. Das Gewicht, der
konfigurierte An/Aus-Schalter, die Methodenschalter und die
Endpunktauswahl stehen im Ergebnis-JSON unter `retriever_config`.
`enable_rerank=True/False` ist wie bei den anderen Adaptern einstellbar.
Text- und Tabellenchunks teilen sich Top-k (`top_k_table_chunks=0`); der
Kontext wird unverändert weitergereicht, vollständige Tabellenmetadaten
erweitern den Prompt nicht. Standardadresse ist `http://127.0.0.1:8001`,
das Core-Budget beträgt 240 Sekunden und der HTTP-Timeout 270 Sekunden.

Die Adapter in `OntologyLightRagRetriever.py` isolieren jeweils einen Baustein
auf dem MACH-Index:

| Adapter | Endpunkt | Aktive Erweiterung |
| --- | --- | --- |
| `MachContextTypedLightRagRetriever` | `/meinERP/typed/lightRag/retrieve` | ERP-Typen und Prädikate ergänzen die Entity-/Relationsqueries |
| `MachContextAnswerTypeLightRagRetriever` | `/meinERP/answerType/lightRag/retrieve` | Nur ATFA im Graphkontext nach der Chunkauswahl |
| `MachContextPriorLightRagRetriever` | `/meinERP/prior/lightRag/retrieve` | Typ-/Prädikatbonus und Expansion gerichteter ERP-Pfade |
| `MachContextEvidenceFusionLightRagRetriever` | `/meinERP/evidenceFusion/lightRag/retrieve` | Zusätzliche Liste aus belegten Assertion-Chunks in der gemeinsamen Fusion |

Alle vier verwenden `mode="mix"` und ein gemeinsames Top-k für Text- und
Tabellenchunks. Das zusätzliche Reranking ist über `enable_rerank` einstellbar;
der aktuelle Sweep verwendet `False` für `k=2/3/5/10`. Methodenschalter und Route
stehen unter `retriever_config`; Dateinamen unterscheiden Methoden und
Rerankingstatus. Defaultadresse, Budget und HTTP-Timeout sind wie oben
`http://127.0.0.1:8001`, 240 und 270 Sekunden. Vor dem Sweep prüft der Adapter,
ob sein POST-Endpunkt im OpenAPI-Schema vorhanden ist. Für die Fusion sind
belegte ERP-Assertions nötig; ohne diese bleibt die native Chunkauswahl erhalten.

`MachContextFastQasaRetriever` ruft `/meinERP/qasa/fast/retrieve` auf. Wie bei
den Pure-Adaptern sind Tabellenzeilen normale Kandidaten innerhalb von
`top_k_chunks`; es gibt keine zusätzliche Tabellenquote. Der Adapter prüft,
dass der Core höchstens `k` Chunks und keinen separaten Tabellenkontext liefert,
und reicht `context` unverändert an das Antwortmodell weiter. Strukturierte
`tables` aus der API werden nicht zusätzlich in den Prompt aufgenommen.
„Fast“ bezeichnet natives QASA mit `max_frontier_nodes=25`, nicht die separate
Ontologiefilter-Variante `qasaOntologyFast`. Das Frontier-Limit ist im Konstruktor
einstellbar und steht neben `top_k_table_chunks=0` und `enable_rerank` im
Ergebnis-JSON. Das Core-Budget beträgt standardmäßig 150 Sekunden, der
HTTP-Timeout 180 Sekunden. Die Standardadresse ist wie bei den Pure-Adaptern
`http://127.0.0.1:8001` und kann mit `base_url` geändert werden.

Ein zweiter LLM-Aufruf bewertet die Antwort gegen
alle Gold-Passagen der Frage aus `src/corpus.jsonl` (eine oder mehrere); die abgerufenen Dokumente werden
dem Judge nicht übergeben.

```powershell
& .\.venv\Scripts\python.exe .\bench\bench_mach_context\Main.py
```

Vor dem gesamten Sweep prüfen die neuen HippoRAG-2-Adapter, Fast QASA und die Unified-LightRAG-Adapter über
`GET /openapi.json`, ob der laufende Core seinen MACH-Endpunkt bereitstellt.
Die Prüfung gilt auch beim direkten Aufruf von `run_benchmark`. Fehlt die
Route, endet der Lauf vor den Fragen mit einem Hinweis auf Core-Neustart und
`base_url`. Die Startskripte verwenden kein automatisches Neuladen: Eine
nach dem Core-Start ergänzte Route ist erst nach einem Neustart erreichbar.

`questions.jsonl` und `corpus.jsonl` müssen aus demselben Generatorlauf
stammen. Der Benchmark prüft diese Gold-Referenzen vor dem ersten Retrieval
und beendet sich bei einer Mischung unterschiedlicher Exporte.

Die Ergebnisdatei im gewählten `output_dir` enthält pro Frage Frage, Referenzantwort,
generierte Antwort, Judge-Urteil samt Rohantwort, Gold-Passagen und abgerufenen
Kontext. In der Konsole erscheint je Frage `korrekt`, `teilweise korrekt` oder
`nicht korrekt`. Der Judge verwendet `yes`, wenn alle wesentlichen Teile belegt
beantwortet sind, `partial`, wenn mindestens ein wesentlicher Teil korrekt ist,
weitere aber fehlen oder unsicher bleiben, und sonst `no`. Zusätzliche Aussagen
ohne Gold-Beleg führen höchstens zu `partial`, ein zentraler Widerspruch zu `no`.
Eine reine Unsicherheitsangabe ohne beantworteten Teil gilt als `no`.

Die Zusammenfassung zählt vollständige, teilweise und nicht korrekte Antworten
getrennt. `llm_judge_accuracy` bleibt der Anteil vollständig korrekter Antworten;
`llm_judge_partial_rate` ist der Anteil teilweise korrekter Antworten. Das Antwortmodell
soll belegte Teilfragen beantworten und fehlende Evidenz ausdrücklich als
Unsicherheit kennzeichnen.
