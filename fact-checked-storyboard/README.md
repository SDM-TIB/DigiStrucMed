# Fact-checked storyboard

From a patient's heart question to a short, checked video. The system finds the medical concepts in the question, looks
them up in a knowledge graph built from clinical guidelines, keeps the ten most relevant guideline sentences, writes a
short spoken script from them, checks every line against its own sentence, and turns the checked script into an
animated doctor–patient video. Every medical line in the video can be traced to a guideline sentence and its page.

## How it works

1. **Concepts.** The words of the question are matched to the concept names in the graph. A near match is offered as
   "Did you mean …?" before it is used. (`question_to_video/graph_facts.py`)
2. **Facts.** Fixed SPARQL queries find the claims and recommendations that name these concepts; fixed rules keep the
   ten best sentences. (`graph_facts.py`)
3. **Script.** A writer model (gpt-oss-20b) writes one plain line per fact. Code checks each line (no new numbers,
   cautions kept, abbreviations spelled out from the graph), and a judge model (gpt-oss-120b) checks it against its
   sentence. A failing line is rewritten once or removed. (`graph_script.py`, `new_judge.py`)
4. **Scenes.** Code chooses the camera, the actions and one object for each line from fixed lists. (`director.py`,
   `timeline.py`)
5. **Video.** A computer voice reads each line, a speech model listens back and stops the video if any word differs, and
   the scene is drawn frame by frame. (`make_video.py`, `speech_check.py`, `video_kit/`)

The demo page (`demo_page.py`, `demo_page.html`) shows these steps for one question. The writer and the judge run on
Groq; everything else runs locally: the knowledge graph in GraphDB, and the video step with the
[Lemo-Opuscar](https://github.com/lemomo-ai/lemo-opuscar) toolkit (Kokoro voice, Whisper speech check, headless browser).

## Contents

| Folder | Contents |
|---|---|
| `question_to_video/` | the pipeline and the demo page |
| `knowledge-graph/` | the graph's design: EER, ontology, RML mapping, SHACL shapes |
| `docker/` | the files to run the system in containers |

## Requirements

- Docker Desktop, or Docker Engine with Compose 2.24 or newer.
- About 11 GB of free disk: app image 7.5 GB, GraphDB image 0.7 GB, loaded graph about 0.5 GB, data package 1.2 GB.
  No GPU is needed.
- The data package (the knowledge graph and the files built from UMLS), from the project team.
- A UMLS licence (free, uts.nlm.nih.gov), because the data package contains UMLS content.
- A Groq API key (free, console.groq.com) for the writer and the judge.
- A GraphDB licence file (free, from Ontotext). GraphDB answers no query without one.

## Running

Run these from this folder.

1. Unpack the data package into `docker/`:
   ```
   tar -xzf question-to-video-data.tar.gz -C docker
   ```
   This gives `docker/private-data/` with `graph/`, `pipeline-data/`, `graph-tables/` and `runs/`. To check that it
   arrived complete: `cd docker/private-data && sha256sum -c SHA256SUMS`
2. Copy `docker/env.example` to `docker/.env` and fill in `GROQ_API_KEY` and `GRAPHDB_LICENSE`.
3. Start:
   ```
   docker compose -f docker/docker-compose.yml up --build -d
   ```
   The first start builds the image (about 10 minutes) and loads the graph into GraphDB (about 1 minute).
4. Open http://localhost:8770 for the demo page, and http://localhost:7200 for GraphDB (repository `dec1_guideline`).

The three example questions on the page use saved model answers and cost no tokens. A new question uses about
11,000–36,000 Groq tokens. Making a video takes one to two minutes and uses no Groq tokens.

To stop: `docker compose -f docker/docker-compose.yml stop`. To remove everything, including the loaded graph:
`docker compose -f docker/docker-compose.yml down -v`.

## Checking that it reproduces

```
docker compose -f docker/docker-compose.yml exec app python docker/check_reproduce.py
```

For the three example questions this compares the ten facts, in order, with `docker/expected_facts.json` and prints
SAME or DIFFERENT for each.

## The knowledge graph

**Design.** The EER (`knowledge-graph/eer/EER.drawio`, pages A–C as PNG) is implemented as the ontology
(`ontology/digilearn.ttl`). A guideline sentence is a Statement (a Recommendation when it has a class and a level of
evidence), linked to its page and guideline. A Claim is one thing a sentence says, such as "SGLT2 inhibitor treats
reduced ejection fraction"; TreatmentClaim, PreventionClaim and SideEffectClaim are kinds of ConditionClaim. The SHACL
shapes (`shapes/guideline-kg-shapes.ttl`) check the graph against this design.

**How it was built.**

1. The guidelines' page transcriptions were split into sentences and table rows, each with its guideline, its page and,
   where given, its class and level of evidence.
2. A model (gpt-oss-20b) read each sentence and marked what it recommends, for whom, and which claims it makes.
3. The marked words were linked to UMLS 2026AB concepts.

   The results of these three steps are tables (`graph-tables/` in the data package): one row per sentence, per
   claim, per concept, and so on.
4. The RML mapping (`mapping/guideline-kg.rml.ttl`) is the rule for turning each table row into nodes and links of the
   graph. SDM-RDFizer applied it and wrote the graph as one N-Quads file.
5. The graph was checked (counts per class, every sentence read back word for word, the SHACL shapes) and loaded into
   GraphDB with the settings in `docker/graphdb/dec1_guideline-config.ttl`. Its ruleset, `rdfsplus-optimized`, is
   needed: the queries rely on its inferences, for example that every TreatmentClaim is also a ConditionClaim.

## Updates

Pull the branch and run `up --build -d` again. When a new data package is announced, replace `docker/private-data/`
with it and reload the graph: `down -v`, then `up -d`.

## Limitations

- No clinical expert has reviewed the scripts. The judge is a model, so its approval is a check, not a proof.
- The choice of the ten facts has no expert-made reference yet.
- The graph still contains some table fragments stored as sentences, some wrong concept links and some near-duplicate
  sentences.
- The models run on Groq. Saved answers are reused exactly, but a new question can get different answers on different
  days.
