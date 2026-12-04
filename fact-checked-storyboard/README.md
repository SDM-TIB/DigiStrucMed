# Fact-checked storyboard: from a heart question to a checked video

A patient types a question about their heart. The system finds the medical concepts in it, looks them up in a
knowledge graph built from clinical guidelines, keeps the 10 most relevant guideline sentences, writes a short spoken
script from them, checks every line against its own guideline sentence, and turns the checked script into a short
animated doctor–patient video. Every medical line in the video traces back to a guideline sentence and its page.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Concepts | The question's words are matched to the graph's concept names; a near match is shown as "Did you mean …?" first | `GALLM/graph_facts.py` |
| 2. Facts | Fixed SPARQL queries find the claims and recommendations that name the concepts; fixed rules keep the 10 best sentences | `GALLM/graph_facts.py` |
| 3. Script | A writer model (gpt-oss-20b) writes one plain line per fact; short forms are spelled out from the graph; code checks (no new numbers, cautions kept) and a judge model (gpt-oss-120b) check each line against its sentence; a failing line is rewritten once or removed | `GALLM/graph_script.py`, `GALLM/new_judge.py` |
| 4. Scenes | Code picks the camera, the doctor's and the patient's actions and one object for each line, from fixed lists | `GALLM/director.py`, `GALLM/timeline.py` |
| 5. Video | A computer voice reads each line; a speech model listens back and stops the video if any word differs; the scene is drawn frame by frame | `GALLM/make_video.py`, `GALLM/speech_check.py`, `GALLM/video_kit/` |

The demo page (`GALLM/demo_page.py`, `GALLM/demo_page.html`) shows all five steps for one question.

What runs where: the knowledge graph is in GraphDB, the writer and the judge run on Groq, and everything else runs
on your own computer (the video step uses the toolkit [Lemo-Opuscar](https://github.com/lemomo-ai/lemo-opuscar): the
Kokoro voice, the Whisper speech check and a headless browser). The demo page itself loads nothing from outside: even
its font (Fredoka, SIL Open Font License) is in `GALLM/fonts/`.

## Folders

| Folder | What is in it |
|---|---|
| `GALLM/` | the pipeline and the demo page |
| `knowledge-graph/` | the graph's design: EER, ontology, RML mapping, SHACL shapes |
| `docker/` | everything to run the system in containers |

## Run it with Docker

### What you need

| You need | Why |
|---|---|
| Docker Desktop (or Docker Engine with Compose 2.24+) | runs the containers |
| About 11 GB of free disk | measured: app image 7.5 GB (most of it the video tools: speech models, headless browser), GraphDB image 0.7 GB, the loaded graph about 0.5 GB, the data package 1.2 GB; each video about 4 MB |
| The private data package (from the project team) | the knowledge graph and the files built from UMLS |
| A UMLS licence (uts.nlm.nih.gov, free) | the data package contains UMLS content |
| Your own Groq API key (console.groq.com, free) | the writer and the judge models |
| Your own GraphDB licence file (the free licence from Ontotext) | GraphDB answers no query without one |

No GPU is needed. Memory: GraphDB is given at most 4 GB (setting `GRAPHDB_MEMORY`); the whole system was tested on a
laptop with 16 GB.

### Steps

1. **Put the data package** in `docker/private-data/`. It holds `graph/` (the knowledge graph), `gallm-data/` (concept
   names and everyday names), `graph-tables/` (the tables the graph is built from) and `runs/` (saved model answers).
   Check it: `cd docker/private-data && sha256sum -c SHA256SUMS`
2. **Add your keys:** copy `docker/env.example` to `docker/.env` and fill in `GROQ_API_KEY` and `GRAPHDB_LICENSE`.
3. **Start** (from this folder):
   ```
   docker compose -f docker/docker-compose.yml up --build -d
   ```
   The first start builds the image (about 10–15 minutes) and loads the graph into GraphDB (about 1 minute).
   Later starts take seconds.
4. **Open** http://localhost:8770 for the demo page, and http://localhost:7200 for GraphDB (repository `dec1_guideline`).
5. **Check that it reproduces:**
   ```
   docker compose -f docker/docker-compose.yml exec app python docker/check_reproduce.py
   ```
   For the three example questions it compares the 10 facts, in order, with the expected ones
   (`docker/expected_facts.json`) and prints SAME or DIFFERENT.

The three example questions on the page cost no tokens (their answers are in the data package). A new question costs
about 11,000–36,000 Groq tokens; "Make the video" costs nothing and takes one to two minutes.

| To | Run (from this folder) |
|---|---|
| stop | `docker compose -f docker/docker-compose.yml stop` |
| start again | `docker compose -f docker/docker-compose.yml up -d` |
| remove everything, including the loaded graph | `docker compose -f docker/docker-compose.yml down -v` |

## The knowledge graph

**Design.** The EER (`knowledge-graph/eer/EER.drawio`, pictures `EER-page-A/B/C.png`) is turned into the ontology
(`ontology/digilearn.ttl`). A guideline sentence is a Statement (a Recommendation when it has a class and a level),
with its page and guideline. A Claim is one thing a sentence says ("SGLT2 inhibitor treats reduced ejection
fraction"); Treatment, Prevention and SideEffect claims are kinds of ConditionClaim. Each kind of link to a sentence
has its own name (`claimInStatement`, `readingInStatement`, …). The SHACL shapes (`shapes/guideline-kg-shapes.ttl`)
check the built graph against this design.

**How the graph is made.**

1. **Guideline pages → sentences.** The guidelines' page transcriptions are cut into sentences and table rows, each
   with its guideline, page and, for a recommendation, its class and level of evidence.
2. **Sentences → readings.** A model (gpt-oss-20b) reads each sentence and marks what it recommends, for whom, and
   the claims it makes (treats, prevents, side effect, interaction, outcome).
3. **Words → concepts.** The marked words are linked to UMLS 2026AB concepts, with the guidelines' own abbreviations;
   SNOMED CT relations between the concepts come from the UMLS API.
4. **Tables → graph.** The results are written as tables (`graph-tables/` in the data package). The RML mapping
   (`mapping/guideline-kg.rml.ttl`) is run once by SDM-RDFizer and gives one N-Quads file, each statement in the named
   graph of its layer (statements, concepts, pages, mentions, readings, claims, abbreviations, labels, ontology).
5. **Checks.** Counts per class, every sentence read back word for word, and the SHACL shapes over the whole graph.
6. **GraphDB.** The file is loaded into repository `dec1_guideline` with the settings in
   `docker/graphdb/dec1_guideline-config.ttl` (ruleset `rdfsplus-optimized`: the queries need its inferences, for
   example that a TreatmentClaim is also a ConditionClaim). In Docker this is done by `docker/load-graph.sh`.

Steps 1–3 need the guideline transcriptions, a model run and a local UMLS copy; their results are the tables in
`graph-tables/` of the data package, which the mapping turns into the graph.

## Sharing

- **The code** is shared through this Git branch. Nobody needs a container from you: Docker builds the same container
  on their computer from these files.
- **The data package** is shared separately (for example a university cloud folder), only with people who hold a UMLS
  licence. It contains UMLS content and guideline sentences word for word, so it never goes into Git or a public place.
- **Keys and licences** are personal: everyone uses their own Groq key and GraphDB licence in their own `docker/.env`.

## When the system changes

| What changed | Who does what |
|---|---|
| The code | Commit and push to this branch. Others run `git pull`, then `docker compose -f docker/docker-compose.yml up --build -d`. |
| Which facts are chosen (ranking, queries) | Run `check_reproduce.py`; if the change is intended, update `docker/expected_facts.json` in the same commit. |
| The knowledge graph | Make a new data package (`sh docker/make-data-package.sh`, see the script for its arguments), share it, and update `docker/expected_facts.json`. Others replace their package and run `docker compose -f docker/docker-compose.yml down -v`, then `up -d`, so the new graph is loaded. |
| Several people at once | Each works on their own branch and opens a pull request into this one. |

## Known limits

- No clinical expert has checked the scripts. The judge is a model: its "supported" is a check, not a proof.
- The choice of the 10 facts has no expert-made ground truth yet.
- The graph still holds some table fragments stored as sentences, some wrong concept links and near-duplicate sentences.
- The models run on Groq: a saved answer is reused exactly, but a new question gets whatever the model answers that day.
