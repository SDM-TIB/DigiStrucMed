"""Part 1 of the graph pipeline (2026-11-18): from a topic request to at most 10 guideline facts, every one read from the
knowledge graph in GraphDB (repository guideline; Guideline_KG until 23 Nov). No sentence search and no model in this part.

1. Concepts of the request: the KG's own names (UMLS names of the concepts the statements name, the guidelines' words the
   linker tied to a concept, abbreviations with their full forms), matched word for word in American spelling, longest name
   first. Words left over may be a joined word, a CHV everyday name, a near spelling or a near meaning (MiniLM, as KG-RAG
   does, Soman et al. 2024); these are only guesses, used once the patient confirms them (21 Nov 2026).
   A "what is X?" question gets X's definition and its source instead of facts (21 Nov 2026).
2. Fixed SPARQL: the claims (treats, prevents, side effect, interaction, outcome) that name the concepts, and the
   recommendation readings (do or avoid, what, for whom) whose target, group, condition or outcome is one of them, in English
   statements of professional guidelines. Lifestyle advice (smoking, exercise, driving) is in the readings, not the claims.
   The queries never change; only the concept codes are filled in.
3. Stop rule: a concept with no claims steps out along dl:broader one level at a time and stops at the first level that has
   claims (ceiling: 3 levels, the depth ToG and PoG settled on).
4. Each fact keeps its statement: recommendation or explanation (the KG's own type), class, level, guideline, page, and the
   path it came through.
5. At most 10 facts: reached directly before via broader; then by how specific the request concepts in the fact are (a
   concept that few claims name, like SGLT2 inhibitor, counts more than one that thousands name, like heart failure: the
   inverse document frequency of search engines, counted on the graph's claims); then graded statements, then recommendations.

Papers behind each step: reports/Pipeline step references.md (in the user's reports folder).

Run: python -m GALLM.graph_facts                     (all ruler topics)
     python -m GALLM.graph_facts --only ruler-016    (some)
     python -m GALLM.graph_facts --name x --request "Explain SGLT2 inhibitors"
"""
import argparse
import http.client
import json
import math
import os
import re
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

from GALLM.text_tools import COMMON, GENERIC, singular, words

# 23 Nov 2026: GraphDB's stored copy of Guideline_KG broke ("Bad IRI string"); the same 17 Nov file was re-imported as
# repository "guideline" (4,661,823 explicit triples, same settings). The broken copy is in gallm-archive-2026-11-21.
# The graph of 1 Dec 2026 (knowledge_graph_2026-12-01.nq). GRAPHDB_ENDPOINT changes the address (in Docker the pipeline
# reaches GraphDB as http://graphdb:7200); GRAPHDB_WORKBENCH is where the viewer's browser reaches GraphDB, for the page's
# links to nodes (unset: the same place as the endpoint).
ENDPOINT = os.environ.get('GRAPHDB_ENDPOINT', 'http://127.0.0.1:7200/repositories/dec1_guideline')
WORKBENCH = os.environ.get('GRAPHDB_WORKBENCH')
DL = 'http://digistructmed.org/digilearn/terms/'
CONCEPT = 'http://digistructmed.org/digilearn/resource/concept/'
PREFIX = f'PREFIX dl: <{DL}>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n'
NAMES_FILE = Path('GALLM/data/graph_names.json')
VECTORS_FILE = Path('GALLM/data/graph_names_vectors.npy')
# Lay names: the UMLS Consumer Health Vocabulary (CHV2011_02 in UMLS 2026AB) strings of the graph's own concepts. Built
# from the local UMLS copy; UMLS content may not be shared (licence section 3), so this file stays on this laptop, never git.
LAY_FILE = Path('GALLM/data/lay_names_chv.json')
MRCONSO = Path(__file__).resolve().parents[2] / 'umls-2026AB' / '2026AB' / 'META' / 'MRCONSO.RRF'
RULER = Path('GALLM/data/ruler_draft.json')
OUT = Path('GALLM/runs/graph-facts-2026-11-18')

MOST_FACTS = 10
MAX_WORDS = 8
MOST_LEVELS = 3
SIMILAR = 0.90  # meaning look-up: only near-identical names count (spelling variants), not related ideas
CLAIM_TYPES = ('TreatmentClaim', 'PreventionClaim', 'SideEffectClaim', 'InteractionClaim', 'OutcomeClaim')
PARTS = ('treatmentConcept', 'conditionConcept', 'secondMedication', 'outcomeConcept')
ROLES = ('hasTarget', 'hasPopulation', 'hasCondition', 'hasOutcome', 'hasException')
SHORT = 4  # a one-word name this short is an abbreviation only when the request writes it in capitals ("ICD", not "tips")
GRADE_ORDER = {'I': 0, 'IIa': 1, 'IIb': 2, 'III': 3}   # the order classes are shown in
# The order facts are ranked in (1 Dec 2026, Diya): a class is not a priority. I, IIa, IIb say "do it" with falling strength;
# III says "do not" (no benefit or harm), a warning, not a weaker "do". So firm advice comes first, either way: I and III
# together, then IIa, then IIb. Before, III came last, so "NSAIDs are not recommended in patients with HF" ranked below
# a "may be considered" and could be cut, against the rule "never drop a caution".
RANK_ORDER = {'I': 0, 'III': 0, 'IIa': 1, 'IIb': 2}
# the ruler's fixed opening is the task, not the topic ("Create a brief patient-education scene that explains ...")
TASK = re.compile(r'^\s*create a brief patient[- ]education scene that (?:explains|introduces|gives)\b', re.I)
STOP = set('''a an the and or of to in on for with without how why what which who whom whose that this these those is are was were
be been can could may might must should would will it its their they them people person using use used about from by as at into
after before when whether also between while both two three four five first main some other gives give example examples simple
word words help helps work works way ways explain explains explained introduce introduces module scene brief create get gets make
makes do does doing done not no yes very more most less much many there here than then so such if only just each every own one
s t'''.split())
SKIP = GENERIC | COMMON | STOP


def sparql(query, endpoint=ENDPOINT):
    """Rows of a SELECT on GraphDB, each a dict of variable -> value (IRIs and literals as plain strings). Plain http.client:
    urllib.request builds an HTTPS certificate store first, and on this PC that crashes Python (OPENSSL_Applink, 2026-11-18)."""
    url = urllib.parse.urlsplit(endpoint)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
    try:
        connection.request('POST', url.path, body=urllib.parse.urlencode({'query': query}),
                           headers={'Accept': 'application/sparql-results+json',
                                    'Content-Type': 'application/x-www-form-urlencoded'})
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f'GraphDB answered {response.status}: {body[:300]!r}')
    finally:
        connection.close()
    result = json.loads(body)
    return [{k: v['value'] for k, v in row.items()} for row in result['results']['bindings']]


def cui_of(iri):
    return iri.rsplit('/', 1)[-1]


def iri(cui):
    return f'<{CONCEPT}{cui}>'


def graphdb_link(node, endpoint=None):
    """The address that opens this node in GraphDB Workbench's Visual graph, in the repository the pipeline queries
    (checked 24 Nov 2026 on GraphDB 11.3: /graphs-visualizations?uri=<IRI>&repositoryId=<repository>)."""
    endpoint = endpoint or ENDPOINT
    base, repository = endpoint.split('/repositories/')[0], endpoint.rsplit('/', 1)[-1]
    if endpoint == ENDPOINT and WORKBENCH:
        base = WORKBENCH.rstrip('/')
    return f'{base}/graphs-visualizations?uri={urllib.parse.quote(node, safe="")}&repositoryId={repository}'


def norm(text):
    """The words of a name or a request as the index keys them: lower case, American spelling, singular."""
    return tuple(singular(w) for w in words(text, english=True))


def values(cuis):
    return ' '.join(iri(c) for c in sorted(cuis))


# ---- 0. red flags: the 112 reply (DRAFT, 21-22 Nov 2026) ------------------------------------------------------------------
# Which symptoms count: the heart-related items of the official German list of when to call 112, gesund.bund.de "Nummern
# für den Notfall" (German page as of 06.10.2025, English page as of 08.06.2022); each item below is that page's own
# wording. The list comes from that page, not from us; the concept codes are what our own concept finder gives for the
# page's words; the word patterns are everyday and German ways of saying the same symptoms. What the doctor then says is in
# EMERGENCY. DRAFT: a clinician must check the list, the patterns and the reply before anything is published.
EMERGENCY = {
    'number': '112',
    # What the doctor says (approved by Diya 22 Nov 2026 as a draft): our own words, written once and shown exactly as
    # written, never by a model. Each line rests on a source: that we cannot tell = what this system can do; "don't wait" =
    # MedlinePlus Chest Pain ("Get immediate medical care if you have chest pain that does not go away ..."); call 112, call
    # when unsure, the call is free from landline or mobile = gesund.bund.de (a mobile without a SIM card cannot call 112,
    # NotrufV § 4 Abs. 8). A clinician must check the words before they are published.
    'reply': {'en': ["I'm sorry you're going through this. {cannot}",
                     "But please don't wait to see if it gets better. Call 112 now.",
                     "If you're not sure it's an emergency, call anyway. The call is free from a landline or a mobile phone."],
              'de': ['Das tut mir leid. {cannot}',
                     'Aber bitte warten Sie nicht ab, ob es besser wird. Rufen Sie jetzt die 112 an.',
                     'Wenn Sie nicht sicher sind, ob es ein Notfall ist, rufen Sie trotzdem an. Der Anruf ist kostenfrei, '
                     'vom Festnetz oder Handy.']},
    'cannot': {'heart_attack': {'en': "I can't tell from here whether it's a heart attack, because I can't examine you.",
                                'de': 'Ob es ein Herzinfarkt ist, kann ich von hier aus nicht sagen, denn ich kann Sie nicht untersuchen.'},
               'other': {'en': "I can't tell from here what is causing this, because I can't examine you.",
                         'de': 'Woher die Beschwerden kommen, kann ich von hier aus nicht sagen, denn ich kann Sie nicht untersuchen.'}},
    'call': {'en': 'Call 112 now.', 'de': 'Rufen Sie jetzt die 112 an.'},
    # for a question that touches a red flag but does not describe it happening now ("What is chest pain?")
    'short': {'en': 'If this is happening to you now: call 112.', 'de': 'Wenn Ihnen das gerade passiert: Rufen Sie die 112 an.'},
    'based_on': [{'name': 'gesund.bund.de, „Nummern für den Notfall“ (Stand 06.10.2025)', 'url': 'https://gesund.bund.de/notfallnummern/'},
                 {'name': 'MedlinePlus, “Chest Pain” (U.S. National Library of Medicine)', 'url': 'https://medlineplus.gov/chestpain.html'}],
}
RED_FLAGS = [
    {'id': 'heart_attack',
     'de': 'einem Herzinfarkt oder Anzeichen dafür (starker Brustschmerz, Atemnot, kalter Schweiß)',
     'en': 'a heart attack or signs of a heart attack (severe chest pain, breathlessness, cold sweats)',
     'cuis': {'C0027051', 'C0008031', 'C0013404', 'C0232431'},
     'words': r"\bchest\b.{0,25}\b(?:pain|painful|hurts?|hurting|aches?|aching|pressure|tight|tightness|squeez\w*)\b|"
              r"\b(?:pain|pressure|tightness|ache)\b.{0,15}\bchest\b|herzinfarkt|brustschmerz|kalter schwei"},
    {'id': 'stroke',
     'de': 'einem Schlaganfall oder Anzeichen dafür (Seh- und Sprachstörungen, Lähmungserscheinungen)',
     'en': 'a stroke or signs of a stroke (visual impairment, slurred speech, paralysis)',
     'cuis': {'C0038454', 'C3665347', 'C0234518', 'C0522224'},
     'words': r"\bslurr\w*\b|\bcan'?t (?:speak|talk|see|move my)\b|schlaganfall|sehstörung|sprachstörung|lähmung"},
    {'id': 'unconscious',
     'de': 'Ohnmacht oder Bewusstlosigkeit',
     'en': 'loss of consciousness (fainting) or impaired consciousness',
     'cuis': {'C0041657', 'C0039070', 'C0234428'},
     'words': r"\b(?:passed out|blacked out|fainted|fainting|faint)\b|ohnmacht|bewusstlos"},
    {'id': 'breathing',
     'de': 'Atemnot und starken Asthmaanfällen',
     'en': 'shortness of breath or severe asthma attacks',
     'cuis': {'C0013404', 'C0347950', 'C0848168'},
     'words': r"\b(?:can'?t|cannot|can not|struggling to|hard to|trouble|difficulty|unable to)\s+(?:breathe|breathing)\b|"
              r"\bshort of breath\b|atemnot|asthmaanfall"},
]
# Whether the question describes the person's own symptom now. An unchecked rule of thumb (the research found no measured
# method): first person or a time word, and no sign that it is over ("after my heart attack", "two years ago"). It only
# decides whether a video is also made; the banner shows either way.
NOW_WORDS = re.compile(r"\b(?:i|i'm|im|i've|ive|my|me|now|right now|currently|at the moment|since|today|tonight|"
                       r"this morning|ich|mein|meine|mir|mich|jetzt|gerade|seit)\b", re.I)
PAST_WORDS = re.compile(r"\b(?:after (?:my|a|the|an)|ago|last (?:year|month|week)|years? before|history of|previous|in the past|"
                        r"had (?:a|an|my)|nach (?:meinem|einem))\b", re.I)


def red_flags(request, found):
    """The official 112 items a question touches: through a concept found in it (sure or only guessed; a guessed red flag
    shows the banner too, since showing it costs little and missing it could cost much) or through everyday or German
    wording of the same symptom."""
    cuis = {f['cui'] for f in found}
    low = request.lower()
    return [flag for flag in RED_FLAGS if cuis & flag['cuis'] or re.search(flag['words'], low)]


def describes_now(request):
    return bool(NOW_WORDS.search(request)) and not PAST_WORDS.search(request)


def emergency_banner(flags, now):
    """What the page shows: for a symptom now, the doctor's fixed reply (it names a heart attack only when the question
    touches one); otherwise only the short line. All of it fixed text; nothing is written by a model."""
    cannot = EMERGENCY['cannot']['heart_attack' if any(f['id'] == 'heart_attack' for f in flags) else 'other']
    reply = {lang: [line.format(cannot=cannot[lang]) for line in lines] for lang, lines in EMERGENCY['reply'].items()}
    return {'number': EMERGENCY['number'], 'now': now, 'items': [f['id'] for f in flags], 'reply': reply,
            'call': EMERGENCY['call'], 'short': EMERGENCY['short'], 'based_on': EMERGENCY['based_on']}


# ---- 1. the KG's names ---------------------------------------------------------------------------------------------------

NAME_QUERIES = {
    # UMLS names of every concept a statement names
    'name': PREFIX + 'SELECT DISTINCT ?c ?s WHERE { ?f dl:mentionsConcept ?c . ?c dl:name ?s }',
    # the guidelines' own words the linker tied to a concept, with how often
    'words': PREFIX + '''SELECT ?c ?s (COUNT(?m) AS ?n) WHERE { ?m dl:surfaceForm ?s ; dl:hasLinkSet ?l . ?l dl:effectiveConcept ?c }
                          GROUP BY ?c ?s''',
    # abbreviations the model marked, with the full form the guideline gives, both tied to the phrase's concept
    'abbreviation': PREFIX + '''SELECT DISTINCT ?c ?s ?full WHERE { ?e dl:fullForm ?full ; dl:surfaceForm ?s ; dl:headConcept ?c }''',
}


def build_names(query=sparql):
    """name key -> {cui: weight}, read from the KG. A concept's own name weighs 1, the guidelines' words weigh how often they
    were linked to it, so a phrase linked to two concepts goes to the one the guidelines use it for most."""
    names = defaultdict(Counter)
    for row in query(NAME_QUERIES['name']):
        names[' '.join(norm(row['s']))][cui_of(row['c'])] += 1
    for row in query(NAME_QUERIES['words']):
        names[' '.join(norm(row['s']))][cui_of(row['c'])] += int(row['n'])
    for row in query(NAME_QUERIES['abbreviation']):
        for text in (row['s'], row['full']):
            names[' '.join(norm(text))][cui_of(row['c'])] += 1
    return {key: dict(counts) for key, counts in names.items() if key}


def load_names(rebuild=False, query=sparql):
    if rebuild or not NAMES_FILE.exists():
        NAMES_FILE.write_text(json.dumps(build_names(query), ensure_ascii=False), encoding='utf-8')
    return json.loads(NAMES_FILE.read_text(encoding='utf-8'))


def build_lay_names(names, rows):
    """name key -> {cui: count} for the CHV strings (English, not suppressed) of concepts the graph names, keyed like the
    graph's names. A key the graph already has is left out (the graph's own name wins), and so are generic or short single
    words. Used only to find concepts: never shown, spoken or written into a video."""
    graph = {c for counts in names.values() for c in counts}
    lay = defaultdict(Counter)
    for cui, string in rows:
        if cui in graph:
            key = ' '.join(norm(string))
            parts = key.split()
            if key and key not in names and not all(p in STOP for p in parts) and not (
                    len(parts) == 1 and (key in SKIP or len(key) <= SHORT)):
                lay[key][cui] += 1
    return {key: dict(counts) for key, counts in lay.items()}


def chv_rows(mrconso=MRCONSO):
    """(cui, string) of every English, not suppressed CHV row of the local UMLS (MRCONSO columns: 0 CUI, 1 LAT, 11 SAB,
    14 STR, 16 SUPPRESS)."""
    with open(mrconso, encoding='utf-8') as f:
        for line in f:
            p = line.split('|')
            if p[11] == 'CHV' and p[1] == 'ENG' and p[16] == 'N':
                yield p[0], p[14]


def load_lay_names(names, rebuild=False, mrconso=MRCONSO):
    """The lay names, built once from the local UMLS. None when neither the file nor the UMLS copy is there (then the
    look-up is skipped, and the page still runs)."""
    if rebuild or not LAY_FILE.exists():
        if not Path(mrconso).exists():
            print(f'No lay names: {LAY_FILE} and {mrconso} are both missing.', flush=True)
            return None
        LAY_FILE.write_text(json.dumps(build_lay_names(names, chv_rows(mrconso)), ensure_ascii=False), encoding='utf-8')
    return json.loads(LAY_FILE.read_text(encoding='utf-8'))


def topic_words(request):
    return norm(TASK.sub('', request))


def best(counts):
    return max(sorted(counts), key=lambda c: counts[c])


def word_forms(word):
    """Other forms of one English word, as a spelling variant: "drive" -> "driving", "driving" -> "drive". Plain word + "ing"
    is left out, because it turned "car" into "caring" (ruler-003, "a car engine")."""
    forms = [word[:-1] + 'ing' if word.endswith('e') and len(word) > 3 else '']
    if word.endswith('ing') and len(word) > 5:
        forms += [word[:-3], word[:-3] + 'e']
    return [f for f in forms if f]


def word_form(word, names):
    """The word as the KG names it. A user writes "drive" where the guidelines say "driving" (2026-11-18: the question "When
    can I drive again after getting an ICD?" found only the ICD). A word the KG already names stays as it is."""
    if word in names or word in SKIP:
        return word
    return next((f for f in word_forms(word) if f in names and f not in SKIP), word)


def as_named(request, concepts):
    """The request with each confirmed typo or joined word replaced by the graph name the patient confirmed ("What is
    heartfailure?" -> "What is heart failure?"). Everyday words (method 'lay' or 'similar') stay as the patient said them.
    A word that cannot be found again in the text is left alone."""
    for c in concepts:
        if c.get('confirmed') and c['method'] in ('joined', 'spelling') and c.get('matched'):
            pattern = r'\b' + r'[\s-]+'.join(re.escape(w) + r'\w{0,3}' for w in c['words'].split()) + r'\b'
            found = re.search(pattern, request, re.I)
            if found:
                name = c['matched'][0].upper() + c['matched'][1:] if found.group(0)[0].isupper() else c['matched']
                request = request[:found.start()] + name + request[found.end():]
    return request


def request_tokens(request, names):
    return tuple(word_form(t, names) for t in topic_words(request))


def find_concepts(request, names, similar=None, lay=None, english=None):
    """The request's concepts, longest KG name first. Each: the words, the concept, and how it was found. As in the linker,
    a generic word ("heart", "patients", "treatment") is never a concept on its own, but it is inside a longer name ("heart
    failure"); a run of stop words ("how to") never is.

    Only method 'name' (the KG's own name, word for word) is sure. Every other method is a guess that the patient must
    confirm before it is used (research check, 21 Nov 2026: never map a non-exact match silently), tried in this order on
    the words still left: 'joined' (one word that is a KG name written without its space, "heartfailure"), 'lay' (a CHV
    everyday name, "weak heart"), 'spelling' (one word misspelt or misheard, "heart faliure", "hard failure"), 'similar'
    (MiniLM meaning look-up, at least SIMILAR alike).

    english: real English words, never taken for a typo on their own ("raising" is not "raisin"); by default the word
    list of the meaning look-up's model, when there is one."""
    if english is None:
        english = getattr(similar, 'english', frozenset())
    tokens = request_tokens(request, names)
    # words written in capitals, hyphenated ones split: "S-ICD", "EV-ICD", "CRT-D" and "ICDs" all give "icd" / "crt"
    capitals = {singular(w.lower()) for w in re.findall(r'(?<![A-Za-z])[A-Z][A-Z0-9]+s?(?![a-z])', request)}
    covered = set()
    found = name_runs(tokens, covered, names, capitals, 'name')
    found += joined_words(tokens, covered, names)
    if lay:
        found += name_runs(tokens, covered, lay, capitals, 'lay')
    # a one-word name may be part of a longer misspelt name: "atrial fibrilation" is "atrial fibrillation", not "atrial"
    soft = {at[0] for f in found if f['method'] == 'name' and len(f['_at']) == 1 for at in [f['_at']]}
    spelt, replaced = misspelt(tokens, covered, names, soft, english)
    found = [f for f in found if not set(f['_at']) & replaced] + spelt
    if similar:
        # a phrase that is a KG name word for word was already judged above (and left out on purpose: "tips", "lead"), and a
        # short word is never guessed by meaning
        phrases = [p for p in leftovers(tokens, covered) if p not in names and not (' ' not in p and len(p) <= SHORT)]
        found += similar(phrases)
    return dedupe([{k: v for k, v in f.items() if k != '_at'} for f in found])


def name_runs(tokens, covered, table, capitals, method):
    """Names of `table` in the words not yet covered, longest first. For the KG's own names the concept the guidelines use
    most wins; a lay name with two concepts offers both, and the patient picks."""
    found, i = [], 0
    while i < len(tokens):
        for n in range(min(MAX_WORDS, len(tokens) - i), 0, -1):
            span = set(range(i, i + n))
            key = ' '.join(tokens[i:i + n])
            short = n == 1 and len(key) <= SHORT and key not in capitals
            if not span & covered and key in table and not short and not (n == 1 and key in SKIP) \
                    and not all(t in STOP for t in tokens[i:i + n]):
                cuis = [best(table[key])] if method == 'name' else sorted(table[key])
                found += [{'words': key, 'cui': c, 'method': method, **({} if method == 'name' else {'matched': key}),
                           '_at': tuple(sorted(span))} for c in cuis]
                covered.update(span)
                i += n
                break
        else:
            i += 1
    return found


def split_word(token, names):
    """A KG name of two or three words written as one word ("heartfailure" -> "heart failure"), or None. Each part has at
    least 3 letters."""
    for i in range(3, len(token) - 2):
        first, rest = token[:i], token[i:]
        keys = [f'{first} {rest}'] + [f'{first} {rest[:j]} {rest[j:]}' for j in range(3, len(rest) - 2)]
        for key in keys:
            if key in names and not all(p in STOP for p in key.split()):
                return key
    return None


def joined_words(tokens, covered, names):
    found = []
    for i, token in enumerate(tokens):
        if i in covered or token in names or token in SKIP or len(token) < 7:
            continue
        key = split_word(token, names)
        if key:
            found.append({'words': token, 'cui': best(names[key]), 'method': 'joined', 'matched': key, '_at': (i,)})
            covered.add(i)
    return found


def edit_distance(a, b, most):
    """Edits (insert, delete, change, swap two neighbours) that turn a into b; most + 1 when more than `most`."""
    if abs(len(a) - len(b)) > most:
        return most + 1
    before, row = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        new = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            new[j] = min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (a[i - 1] != b[j - 1]))
            if before is not None and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                new[j] = min(new[j], before[j - 2] + 1)
        if min(new) > most:
            return most + 1
        before, row = row, new
    return row[-1] if row[-1] <= most else most + 1


def allowed_edits(phrase):
    """How many letters may be wrong: none in a phrase under 6 letters, one under 10, two from 10 on."""
    return 0 if len(phrase) < 6 else 1 if len(phrase) < 10 else 2


def misspelt(tokens, covered, names, soft=frozenset(), english=frozenset()):
    """Phrases of words still left that are one word away from a KG name: the other words the same, the different word with
    the same first letter and at most allowed_edits(phrase) edits ("heart faliure", "hard failure" -> "heart failure"). A
    single word counts only when it is no real word: neither used by the graph's names nor in the English word list
    (22 Nov 2026: "raising" had become "raisin"); and the name it becomes is not generic or short. All names at the closest
    distance are offered. `soft`: words found as one-word names, which a longer phrase may take over. Returns the guesses
    and the soft words they took over."""
    known = {w for key in names for w in key.split()} | SKIP | set(english)
    by_size = defaultdict(list)
    for key in names:
        by_size[len(key.split())].append(key)
    hard = covered - set(soft)
    runs, run = [], []
    for i, token in enumerate(tokens):
        if i in hard or token in STOP:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(i)
    if run:
        runs.append(run)
    spans = sorted((r[s:s + n] for r in runs for n in range(min(4, len(r)), 0, -1) for s in range(len(r) - n + 1)),
                   key=lambda span: (-len(span), span[0]))
    found, taken, replaced = [], set(), set()
    for span in spans:
        if (taken | hard) & set(span) or set(span) <= set(soft):
            continue
        words_ = [tokens[i] for i in span]
        phrase, most = ' '.join(words_), allowed_edits(' '.join(words_))
        if not most or all(w in SKIP for w in words_) or (len(words_) == 1 and words_[0] in known):
            continue
        hits = []
        for key in by_size[len(words_)]:
            parts = key.split()
            differ = [(a, b) for a, b in zip(words_, parts) if a != b]
            if len(differ) != 1 or differ[0][0][0] != differ[0][1][0] or abs(len(key) - len(phrase)) > most:
                continue
            if len(parts) == 1 and (key in SKIP or len(key) <= SHORT):
                continue
            distance = edit_distance(differ[0][0], differ[0][1], most)
            if distance <= most:
                hits.append((distance, key))
        if hits:
            closest = min(d for d, _ in hits)
            keys = sorted(k for d, k in hits if d == closest)
            found += [{'words': phrase, 'cui': best(names[k]), 'method': 'spelling', 'matched': k, 'edits': closest,
                       '_at': tuple(span)} for k in keys]
            taken.update(span)
            replaced |= set(span) & set(soft)
    covered |= taken
    return found, replaced


def leftovers(tokens, covered):
    """Runs of uncovered, non-generic words, as phrases of one to three words, for the meaning look-up."""
    runs, run = [], []
    for i, token in enumerate(tokens):
        if i in covered or token in SKIP or len(token) < 3:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(token)
    if run:
        runs.append(run)
    return [' '.join(r[s:s + n]) for r in runs for n in range(min(3, len(r)), 0, -1) for s in range(len(r) - n + 1)]


def dedupe(found):
    seen, out = set(), []
    for f in found:
        if f['cui'] not in seen:
            seen.add(f['cui'])
            out.append(f)
    return out


def english_words(encoder):
    """The whole English words in the model's own word list (all-MiniLM-L6-v2: 22,501 of its 30,522 pieces), already on this
    laptop. On 22 Nov 2026 it held 17 of 18 real words from our questions and none of 17 typos. Empty when the encoder has
    no word list (a test encoder)."""
    tokenizer = getattr(encoder, 'tokenizer', None)
    if tokenizer is None:
        return frozenset()
    return frozenset(w for w in tokenizer.get_vocab() if w.isascii() and w.isalpha())


class MeaningLookup:
    """Leftover words matched to the KG's names by meaning (MiniLM, as in KG-RAG). Only names at least SIMILAR alike count, so
    "ischaemic cardiomyopathy" finds "ischemic cardiomyopathy" but "pill organizer" does not become "pill"."""

    def __init__(self, names, encoder=None, vectors=None):
        import numpy as np
        self.np = np
        self.keys = sorted(names)
        self.names = names
        if encoder is None:
            from GALLM.text_tools import Encoder
            encoder = Encoder()
        self.encoder = encoder
        if vectors is None:
            vectors = self.cached_vectors()
        self.vectors = vectors
        self.english = english_words(encoder)

    def cached_vectors(self):
        if VECTORS_FILE.exists():
            vectors = self.np.load(VECTORS_FILE)
            if len(vectors) == len(self.keys):
                return vectors
        vectors = self.encoder(self.keys)
        self.np.save(VECTORS_FILE, vectors)
        return vectors

    def __call__(self, phrases):
        if not phrases:
            return []
        scores = self.encoder(phrases) @ self.vectors.T
        found, used = [], set()
        for i in self.np.argsort(-scores.max(axis=1)):
            j = int(scores[i].argmax())
            words_ = phrases[i].split()
            if scores[i, j] < SIMILAR or used & set(words_):
                continue
            used.update(words_)
            found.append({'words': phrases[i], 'cui': best(self.names[self.keys[j]]), 'method': 'similar',
                          'matched': self.keys[j], 'score': round(float(scores[i, j]), 3)})
        return found


# ---- 2. fixed SPARQL -------------------------------------------------------------------------------------------------------

# Query A — CLAIMS: claims that name a question concept (treats, prevents, side effect, interaction, outcome),
# with the guideline statement each came from. English statements from professional guidelines only.
CLAIMS = PREFIX + '''SELECT ?claim ?type ?fact ?part ?concept WHERE {
  VALUES ?c { %s }
  VALUES ?p { ''' + ' '.join(f'dl:{p}' for p in PARTS) + ''' }
  VALUES ?type { ''' + ' '.join(f'dl:{t}' for t in CLAIM_TYPES) + ''' }
  VALUES ?part { ''' + ' '.join(f'dl:{p}' for p in PARTS) + ''' }
  ?claim ?p ?c ; a ?type ; dl:claimInStatement ?fact ; ?part ?concept .
  ?fact dl:language "en" ; dl:inGuideline ?g .
  ?g dl:documentType "professional" .
}'''

# Query B — RECOMMENDATION READINGS: do / avoid what, for whom, under which condition (lifestyle advice such as
# smoking, exercise, driving lives here). Same English + professional-guideline filter.
READINGS = PREFIX + '''SELECT ?reading ?fact ?role ?concept ?advice ?operation WHERE {
  VALUES ?c { %s }
  VALUES ?r { ''' + ' '.join(f'dl:{r}' for r in ROLES) + ''' }
  VALUES ?role { ''' + ' '.join(f'dl:{r}' for r in ROLES) + ''' }
  ?reading a dl:RecommendationReading ; dl:status "PRESENT" ; dl:readingInStatement ?fact ; ?r ?e ; ?role ?e2 .
  ?e dl:headConcept ?c . ?e2 dl:headConcept ?concept .
  OPTIONAL { ?reading dl:advice ?advice }
  OPTIONAL { ?reading dl:operation ?operation }
  ?fact dl:language "en" ; dl:inGuideline ?g .
  ?g dl:documentType "professional" .
}'''

# Helper — STATEMENTS: for each statement found by A or B, the guideline's own sentence and what the graph stores about it:
# recommendation or explanation, class and level of recommendation (the grade), page, guideline title and year.
# The graph of 30 Nov 2026: the class and level are values (dl:classOfRecommendation "I"), no longer links to grade nodes, and
# the page comes from the statement's dl:onPage link (a statement no longer stores a dl:pageNumber of its own).
STATEMENTS = PREFIX + '''SELECT ?fact ?text ?rec ?grade ?level ?page ?g ?title ?year WHERE {
  VALUES ?fact { %s }
  ?fact dl:text ?text ; dl:inGuideline ?g .
  ?g dl:title ?title .
  OPTIONAL { ?g dl:year ?year }
  OPTIONAL { ?fact dl:onPage ?onPage . ?onPage dl:pageNumber ?page }
  OPTIONAL { ?fact dl:classOfRecommendation ?grade }
  OPTIONAL { ?fact dl:levelOfEvidence ?level }
  BIND(EXISTS { ?fact a dl:Recommendation } AS ?rec)
}'''

# Helper — BROADER: the parent concept, used only when a concept has no facts (the stop rule in walk(), at most 3 levels).
BROADER = PREFIX + 'SELECT ?c ?parent WHERE { VALUES ?c { %s } ?c dl:broader ?parent }'

# Helper — MEMBERS (29 Nov 2026): the drugs of a drug class, i.e. dl:broader read backwards ("dapagliflozin dl:broader SGLT2
# inhibitor"). A question about a class then also searches its drugs with the same Query A and B. Needs the MED-RT drug -> class
# links (fix graph fixes-2026-11-29, later in the build). Off by default: the real page keeps today's behaviour until approved.
MEMBERS = PREFIX + 'SELECT ?class ?drug WHERE { VALUES ?class { %s } ?drug dl:broader ?class ; a dl:Medication }'
USE_CLASS_MEMBERS = False

# Helper — NARROWER (1 Dec 2026, Diya): the narrower kinds of each question concept, one dl:broader step down ("Heart failure
# with reduced ejection fraction" dl:broader "Heart failure"). A sentence about HFrEF patients then counts as naming heart
# failure when the facts are ranked. It finds nothing new: Query A and B still search only the question's own concepts.
NARROWER = PREFIX + 'SELECT ?c ?narrower WHERE { VALUES ?c { %s } ?narrower dl:broader ?c }'
EXPLANATION_PLACES = 3   # of MOST_FACTS: places kept for explanations (the "why"); unused places go to recommendations

# Helper — DEFINITIONS: the UMLS definition of each question concept (4,275 concepts have one, mostly from MeSH). Part 2 may
# turn one into a plain "what it is" line, checked against the definition like any fact.
DEFINITIONS = PREFIX + 'SELECT ?c ?def ?source WHERE { VALUES ?c { %s } ?c dl:definition ?def OPTIONAL { ?c dl:definitionSource ?source } }'

# Helper — TERMS: the UMLS definitions of the concepts each kept statement names, so part 2 can say a technical word in
# plain words ("arrhythmia" -> "a heart rhythm problem") that the judge can check, the way it checks abbreviation meanings.
TERMS = PREFIX + 'SELECT ?f ?c ?def WHERE { VALUES ?f { %s } ?f dl:mentionsConcept ?c . ?c dl:definition ?def }'
MOST_TERMS = 3  # per statement
# Off since 2026-11-21: the first live run passed a wrong graph link to writer and judge ("lead", the ICD wire, defined as the
# metal), and the definitions of labels like "primary prevention" were too general to help. Switch on only after the
# concept links are validated.
USE_TERMS = False

NAMES_OF = PREFIX + 'SELECT ?c ?name WHERE { VALUES ?c { %s } ?c dl:name ?name }'

LABELS = PREFIX + 'SELECT ?x ?label WHERE { VALUES ?x { %s } ?x rdfs:label ?label }'

# Helper — DETAILS (28 Nov 2026, only for drawing the demo page): for the claims and readings of the kept facts, the label
# the graph stores for each ("recommend: MRAs, beta-blockers, SGLT2 inhibitors"), the guideline's own words for each part of
# a reading (what, for whom, which condition) and its strength and trigger words. Read only: it changes no fact or choice.
DETAILS = PREFIX + '''SELECT ?x ?label ?role ?words ?strength ?trigger ?relation ?subject ?object WHERE {
  VALUES ?x { %s }
  { ?x rdfs:label ?label }
  UNION { VALUES ?role { ''' + ' '.join(f'dl:{r}' for r in ROLES) + ''' } ?x ?role ?part . ?part dl:surfaceForm ?words }
  UNION { ?x dl:strength ?strength }
  UNION { ?x dl:trigger ?trigger }
  UNION { ?x dl:fromReading ?r . ?r dl:relationType ?relation ; dl:subjectPhrase ?s ; dl:objectPhrase ?o .
          ?s dl:surfaceForm ?subject . ?o dl:surfaceForm ?object }
}'''

ALL_CLAIMS = PREFIX + ('SELECT (COUNT(DISTINCT ?claim) AS ?n) WHERE { VALUES ?type { '
                       + ' '.join(f'dl:{t}' for t in CLAIM_TYPES) + ' } ?claim a ?type }')


def claim_total(query=sparql):
    return int(query(ALL_CLAIMS)[0]['n'])


def claims_of(cuis, query=sparql):
    """claim or reading IRI -> {'type', 'fact', 'parts': {part or role: {cui}}} for every claim that names one of the concepts
    and every recommendation reading with one of them as target, group, condition, outcome or exception."""
    if not cuis:
        return {}
    claims = {}
    for row in query(CLAIMS % values(cuis)):
        claim = claims.setdefault(row['claim'], {'type': row['type'].rsplit('/', 1)[-1], 'fact': row['fact'],
                                                 'parts': defaultdict(set)})
        claim['parts'][row['part'].rsplit('/', 1)[-1]].add(cui_of(row['concept']))
    for row in query(READINGS % values(cuis)):
        reading = claims.setdefault(row['reading'], {'type': 'RecommendationReading', 'fact': row['fact'],
                                                     'parts': defaultdict(set), 'advice': row.get('advice', ''),
                                                     'operation': row.get('operation', '')})
        reading['parts'][row['role'].rsplit('/', 1)[-1]].add(cui_of(row['concept']))
    return claims


def members_of(classes, query=sparql):
    """class cui -> the cuis of its drugs (MEMBERS: dl:broader read backwards)."""
    out = defaultdict(set)
    if classes:
        for row in query(MEMBERS % values(classes)):
            out[cui_of(row['class'])].add(cui_of(row['drug']))
    return out


def walk(cuis, query=sparql, members_out=None):
    """The stop rule. Each request concept with claims stays as it is (path: itself). One without steps out along dl:broader
    a level at a time and stops at the first level where some parent has claims, or after MOST_LEVELS levels.
    With USE_CLASS_MEMBERS (29 Nov 2026) a request concept that is a drug class also brings its drugs into the first level
    (path: class, drug); stepping out along dl:broader starts from the concept itself, never from its drugs. `members_out`,
    if given, collects the (class, drug) pairs used.
    Returns {request cui: [(reached cui, path)]} and all claims found."""
    reached, claims = {}, {}
    drugs_of = members_of(set(cuis), query) if USE_CLASS_MEMBERS else {}
    for cui in cuis:
        frontier, level = {cui: [cui]}, 0
        members = drugs_of.get(cui, set())
        for drug in sorted(members):
            frontier.setdefault(drug, [cui, drug])
            if members_out is not None:
                members_out.add((cui, drug))
        while frontier and level <= MOST_LEVELS:
            found = claims_of(set(frontier), query)
            hit = {c for claim in found.values() for part in claim['parts'].values() for c in part} & set(frontier)
            if hit:
                reached[cui] = [(c, frontier[c]) for c in sorted(hit)]
                claims.update({k: v for k, v in found.items()
                               if any(c in hit for part in v['parts'].values() for c in part)})
                break
            level += 1
            if level > MOST_LEVELS:
                break
            nxt = {}
            for row in query(BROADER % values({c for c in frontier if c not in members})):
                parent = cui_of(row['parent'])
                if parent not in nxt:
                    nxt[parent] = frontier[cui_of(row['c'])] + [parent]
            frontier = nxt
        reached.setdefault(cui, [])
    return reached, claims


def statements_of(facts, query=sparql):
    """fact IRI -> its words, recommendation or explanation, classes, levels, pages, guideline and year."""
    out = {}
    for start in range(0, len(facts), 200):
        chunk = sorted(facts)[start:start + 200]
        for row in query(STATEMENTS % ' '.join(f'<{f}>' for f in chunk)):
            s = out.setdefault(row['fact'], {'text': row['text'], 'recommendation': row['rec'] == 'true', 'classes': set(),
                                             'levels': set(), 'pages': set(), 'guideline': row['title'],
                                             'guideline_iri': row.get('g', ''), 'year': row.get('year', '')})
            for key, name in (('grade', 'classes'), ('level', 'levels'), ('page', 'pages')):
                if row.get(key):
                    s[name].add(row[key])
    return out


def names_of(cuis, query=sparql):
    return {cui_of(r['c']): r['name'] for r in query(NAMES_OF % values(cuis))} if cuis else {}


def labels_of(local_names, query=sparql):
    rows = query(LABELS % ' '.join(f'dl:{n}' for n in sorted(local_names)))
    return {r['x'].rsplit('/', 1)[-1]: r['label'] for r in rows}


RELATION_WORDS = {'TREATS': 'treats', 'PREVENTS': 'prevents', 'CAUSES_ADVERSE_EVENT': 'can cause', 'HAS_OUTCOME': 'affects',
                  'INTERACTS_WITH': 'interacts with', 'CAUSES': 'causes', 'ASSOCIATED_WITH': 'is linked to'}


def details_of(nodes, query=sparql):
    """claim or reading IRI -> {'label', 'words': {role: [the guideline's words]}, 'strength', 'trigger'}, for the demo page;
    a claim also gets 'said': the guideline's own words for it (subject, relation, object of the reading it came from).
    If the query fails, the page keeps its old names: {} is returned."""
    out = {}
    try:
        for start in range(0, len(nodes), 200):
            chunk = sorted(nodes)[start:start + 200]
            for row in query(DETAILS % ' '.join(f'<{n}>' for n in chunk)):
                d = out.setdefault(row['x'], {'label': '', 'words': {}, 'strength': '', 'trigger': ''})
                if row.get('label'):
                    d['label'] = row['label']
                if row.get('role') and row.get('words'):
                    words = d['words'].setdefault(row['role'].rsplit('/', 1)[-1][3:].lower(), [])
                    if row['words'] not in words:
                        words.append(row['words'])
                for key in ('strength', 'trigger'):
                    if row.get(key):
                        d[key] = row[key]
                if row.get('relation') and row.get('subject') and row.get('object'):
                    verb = RELATION_WORDS.get(row['relation'], row['relation'].lower().replace('_', ' '))
                    d['said'] = f"{row['subject']} {verb} {row['object']}"
    except Exception:   # a drawing aid only: never let it stop Part 1
        return {}
    for d in out.values():
        d['words'] = {role: sorted(words) for role, words in d['words'].items()}
    return out


# ---- 3. choose at most 10 ---------------------------------------------------------------------------------------------------

def specificity(reached, claims, total):
    """request cui -> log(total claims / claims naming it): rare concepts weigh more (inverse document frequency)."""
    named = Counter(c for claim in claims.values() for c in {c for part in claim['parts'].values() for c in part})
    return {request_cui: max(math.log(total / (1 + sum(named[cui] for cui, _ in hits))), 0.0)
            for request_cui, hits in reached.items() if hits}


def narrower_of(cuis, query=sparql):
    """narrower cui -> the question concept it is a kind of (one dl:broader step down). A question concept itself is never
    counted as the narrower kind of another one."""
    out = {}
    if cuis:
        for row in query(NARROWER % values(cuis)):
            n = cui_of(row['narrower'])
            if n not in cuis:
                out.setdefault(n, cui_of(row['c']))
    return out


def facts_of(reached, claims, statements, weight=None, narrower=None):
    """One fact per statement, with the claims in it, the request concepts they name, their weight, and the shortest path.
    `narrower` (narrower cui -> request cui): a claim naming a narrower kind of a request concept also names that concept
    (1 Dec 2026); it is as direct as the concept itself, so it adds no hops."""
    weight, narrower = weight or {}, narrower or {}
    via = {}  # reached cui -> (request cui, path)
    for request_cui, hits in reached.items():
        for cui, path in hits:
            via.setdefault(cui, (request_cui, path))
    facts = {}
    for iri_, claim in claims.items():
        concepts = {c for part in claim['parts'].values() for c in part}
        hits = {via[c][0] for c in concepts if c in via}
        if not hits or claim['fact'] not in statements:
            continue
        fact = facts.setdefault(claim['fact'], {'statement': statements[claim['fact']], 'claims': [], 'joins': set(),
                                                'hops': 99, 'paths': {}})
        fact['claims'].append({'iri': iri_, **claim})
        fact['joins'] |= hits | {narrower[c] for c in concepts if c in narrower and c not in via}
        for c in concepts:
            if c in via:
                request_cui, path = via[c]
                fact['hops'] = min(fact['hops'], len(path) - 1)
                if len(path) < len(fact['paths'].get(request_cui, path + [None])):   # keep the shortest way in
                    fact['paths'][request_cui] = path
    for fact in facts.values():
        fact['weight'] = round(sum(weight.get(c, 1.0) for c in fact['joins']), 3)
        fact['top'] = max((weight.get(c, 1.0) for c in fact['joins']), default=0.0)
    return facts


def rank_key(fact):
    """1 Dec 2026 (Diya): relevance before class. How many of the question's concepts a fact names (its weight) now comes
    before the class, so a Class IIa sentence about the patient's own condition beats a Class I sentence about other
    patients. The class only orders facts that are equally relevant."""
    s = fact['statement']
    grade = min((RANK_ORDER.get(g, 9) for g in s['classes']), default=9)
    return (fact['hops'], -round(fact.get('top', 0.0)), -round(fact.get('weight', len(fact['joins'])), 3), grade,
            not s['recommendation'], len(s['text']))


# The same recommendation is often stored several times: from two guidelines, or as the sentence and as its table row
# ("... in patients with HFrEF. 707,730; I; B"). Compared without a leading "Recommendations:" and without the trailing
# reference numbers, a copy is a statement whose words all appear in another one that is at most a quarter longer. Extra
# words that negate ("not recommended") never make a copy. Checked by eye on the 45 ruler topics on 2026-11-18: 17 pairs
# found, all real copies; "finerenone" and "SGLT2 inhibitors" in otherwise equal sentences stay apart.
HEADER = re.compile(r'^\s*(?:recommendations?|what to do and what not to do)[^:]{0,80}:\s*', re.I)
CITATION = re.compile(r'(?<=[.)])\s*\d[\d,–\-]*(?:\s*;.*)?$')
NEGATION = {'not', 'no', 'never', 'without', 'avoid', 'nor', 'cannot', 'neither'}
COPY_SHARE = 0.8


def statement_words(text):
    core = CITATION.sub('', HEADER.sub('', str(text).strip()))
    return {w for w in re.findall(r'[a-z0-9]+', core.lower()) if len(w) > 1 or w.isdigit()}


def near_copy(a_text, b_text):
    a, b = statement_words(a_text), statement_words(b_text)
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    return bool(small) and small <= big and len(small) / len(big) >= COPY_SHARE and not (big - small) & NEGATION


def choose(facts, request_cuis=None, most=MOST_FACTS, weight=None, stats=None):
    """The best `most` facts: direct before via broader; then the most specific request concept they name (rounded, so
    near-equal concepts tie); then the weight of all request concepts they name (a narrower kind counts); then the class
    (I and III, then IIa, then IIb); then recommendation before explanation; then the shorter statement. Up to 3 of 10
    places go to explanations. A fact that names only request concepts less than half as specific as the
    request's most specific one is left out: fewer facts beat off-topic ones (KAPING, SubgraphRAG), so "loss of appetite
    in heart failure" does not fill its places with heart-failure drug advice. A near copy of a fact already chosen is
    skipped, so its place goes to the next fact. `stats`, if given, is filled with how many facts each cut left (the page's
    funnel)."""
    if weight:
        floor = max(weight.values()) / 2
        facts = {k: v for k, v in facts.items() if any(weight.get(c, 0.0) >= floor for c in v['joins'])}
    # 1 Dec 2026 (Diya): up to EXPLANATION_PLACES of every MOST_FACTS places are kept for explanations (the "why"), the rest
    # for recommendations; a first pass fills each kind up to its share, a second pass gives unused places to the other kind.
    explanations = most * EXPLANATION_PLACES // MOST_FACTS
    share = {True: most - explanations, False: explanations}   # key: is a recommendation
    ranked = sorted(facts.items(), key=lambda kv: (rank_key(kv[1]), kv[0]))
    chosen, copies, seen = [], 0, set()
    for second_pass in (False, True):
        for key, fact in ranked:
            if len(chosen) == most:
                break
            if key in seen:
                continue
            rec = fact['statement']['recommendation']
            if not second_pass and sum(f['statement']['recommendation'] == rec for _, f in chosen) >= share[rec]:
                continue
            # a reserved place is for an explanation that names every question concept (a narrower kind counts); a weaker
            # explanation competes only for the places left in the second pass (Diya, 1 Dec 2026)
            if not second_pass and not rec and weight and not set(weight) <= fact['joins']:
                continue
            seen.add(key)
            if any(near_copy(fact['statement']['text'], kept['statement']['text']) for _, kept in chosen):
                copies += 1
                continue
            chosen.append((key, fact))
    chosen.sort(key=lambda kv: (rank_key(kv[1]), kv[0]))
    if stats is not None:
        stats.update(on_topic=len(facts), near_copies=copies, kept=len(chosen), below_cut=len(facts) - copies - len(chosen))
    return chosen


# The queries the page shows: the SPARQL texts actually sent for one question, by name. Long VALUES lists are cut to three
# items plus a comment, so the text stays readable and still runs.
QUERY_NAMES = [('Query A — claims', CLAIMS), ('Query B — recommendation readings', READINGS),
               ('Helper — statements (sentence, grade, page, guideline)', STATEMENTS), ('Helper — broader concept', BROADER),
               ('Helper — definitions of the question concepts', DEFINITIONS),
               ('Helper — definitions of the words in the kept statements', TERMS),
               ('Helper — drugs of a drug class', MEMBERS), ('Helper — narrower kinds of the question concepts', NARROWER)]


def first_sentence(text, most=240):
    text = re.sub(r'\s+', ' ', str(text)).strip()
    cut = re.split(r'(?<=[a-z)\]])\. ', text, maxsplit=1)[0].rstrip('.') + '.'
    return cut if len(cut) <= most else cut[:most].rsplit(' ', 1)[0] + ' …'


def term_rows(fact_iris, query=sparql):
    """fact IRI -> {cui: definition} for the concepts the statement names that have a UMLS definition."""
    out = defaultdict(dict)
    if fact_iris:
        for row in query(TERMS % ' '.join(f'<{f}>' for f in sorted(fact_iris))):
            out[row['f']].setdefault(cui_of(row['c']), row['def'])
    return out


def terms_of(statement, defined, names, most=MOST_TERMS):
    """The technical words of one statement that the graph defines: a concept counts only if every word of its name is in
    the statement (so it is a word the patient would hear) and it is not a generic word. At most `most`, longest name first."""
    said = {singular(w) for w in words(statement)}
    found = []
    for cui, definition in defined.items():
        name = names.get(cui, '')
        parts = [singular(w) for w in words(name)]
        if parts and all(p in said for p in parts) and name.lower() not in SKIP:
            found.append({'cui': cui, 'term': name, 'definition': first_sentence(definition)})
    return sorted(found, key=lambda t: -len(t['term']))[:most]


def definitions_of(cuis, query=sparql):
    """cui -> its UMLS definition (one per concept) and the UMLS source it came from (MEDLINEPLUS, MSH, NCI ...), for the
    question's own concepts."""
    if not cuis:
        return {}
    found = {}
    for row in query(DEFINITIONS % values(cuis)):
        found.setdefault(cui_of(row['c']), {'definition': row['def'], **({'source': row['source']} if row.get('source') else {})})
    return found


# A "what is X?" question (21 Nov 2026): it starts like one, and every other word belongs to one concept's name.
DEFINITION_START = re.compile(r"^\s*(?:what\s*(?:'|’)?\s*s\b|whats\b|what\s+(?:is|are|does|do)\b|define\b|definition\s+of\b|"
                              r"meaning\s+of\b)", re.I)
DEFINITION_WORDS = set(norm('what whats s is are a an the does do mean means meant by define definition of meaning exactly '
                            'actually please'))


def asks_what_is(request, tokens, concepts):
    """The one concept a "what is X?" question asks about, or None. "What is heart failure?" and "What does HFrEF mean?" ask
    for a definition; "What is the best treatment for heart failure?" does not, because "best" and "treatment" are not part
    of the concept's name."""
    if not DEFINITION_START.match(request):
        return None
    rest = {t for t in tokens if t not in DEFINITION_WORDS}
    return next((c for c in concepts if rest and rest == set(c['words'].split())), None)


def shorten_values(text, most=6):
    def cut(m):
        items = m.group(2).split()
        if len(items) <= most:
            return m.group(0)
        return f'VALUES ?{m.group(1)} {{ ' + ' '.join(items[:3]) + f'\n    # … and {len(items) - 3} more\n  }}'
    return re.sub(r'VALUES \?(c|fact|f) \{ ([^}]*) \}', cut, text)


def shown_queries(sent):
    """One entry per query name, in the order first sent: the first text sent and how often that query was sent (once per
    question concept or broader level for A and B, once per batch of statements for the helper)."""
    out = {}
    for text in sent:
        for name, template in QUERY_NAMES:
            if text.startswith(template.split('%s')[0]):
                out.setdefault(name, {'name': name, 'text': shorten_values(text), 'times': 0})['times'] += 1
                break
    return list(out.values())


# ---- 4. fact text ------------------------------------------------------------------------------------------------------------

def fact_text(fact, names, labels):
    """Rule-based text of a fact, as KAPING and KG-RAG write triples: (concept, claim type, concept) for each claim, then the
    statement's type, grade, guideline and page, and the path when it was reached through a broader concept."""
    s = fact['statement']
    triples = []
    show = lambda cs: ' / '.join(names.get(c, c) for c in sorted(cs)) or '?'
    for claim in fact['claims']:
        parts = claim['parts']
        if claim['type'] == 'RecommendationReading':
            who = '; '.join(f'{role[3:].lower()}: {show(parts[role])}' for role in ROLES[1:] if parts.get(role))
            action = ' '.join(x for x in (claim.get('advice', ''), claim.get('operation', '').lower()) if x) or 'reading'
            triples.append(f'({action}, {show(parts.get("hasTarget", set()))}' + (f'; {who})' if who else ')'))
            continue
        first = parts.get('treatmentConcept') or parts.get('secondMedication') or set()
        second = (parts.get('conditionConcept') or parts.get('outcomeConcept') or
                  (parts.get('secondMedication') if 'treatmentConcept' in parts else set()) or set())
        triples.append(f'({show(first)}, {labels.get(claim["type"], claim["type"])}, {show(second)})')
    kind = 'recommendation' if s['recommendation'] else 'explanation'
    grade = ', '.join(f'Class {g}' for g in sorted(s['classes'], key=lambda g: GRADE_ORDER.get(g, 9)))
    level = ', '.join(f'Level {lv}' for lv in sorted(s['levels']))
    pages = ', '.join(f'p. {p}' for p in sorted(s['pages'], key=int))
    title = s['guideline'] if not s['year'] or s['year'] in s['guideline'] else f'{s["guideline"]} {s["year"]}'
    source = '; '.join(x for x in (title, pages) if x)
    members = fact.get('member_of', set())
    paths = [(' -> has drug -> ' if request in members else ' -> broader -> ').join(names.get(c, c) for c in path)
             for request, path in fact['paths'].items() if len(path) > 1]
    head = '; '.join(sorted(set(triples)))
    tail = ', '.join(x for x in (kind, grade, level) if x)
    via = f' [via {"; ".join(paths)}]' if paths else ''
    return f'{head} — {tail} — {source}{via}\n    statement: "{s["text"]}"'


def fact_graph(fact, names, labels, details=None):
    """The fact's own piece of the graph, for drawing it on the demo page (21 Nov 2026): each claim or reading with its
    action (or claim type) and the concepts it links, by role, plus the broader-concept path that reached it. Read only:
    nothing here changes which facts are chosen. With `details` (28 Nov 2026) each one also carries the graph's own label,
    and a reading the guideline's words per part, its strength and its trigger words."""
    details = details or {}
    claims = []
    for claim in fact['claims']:
        parts = claim['parts']
        if claim['type'] == 'RecommendationReading':
            action = ' '.join(x for x in (claim.get('advice', ''), claim.get('operation', '').lower()) if x) or 'reading'
            roles = [(role[3:].lower(), parts.get(role, set())) for role in ROLES]
        else:
            action = labels.get(claim['type'], claim['type'])
            roles = [(part.replace('Concept', '').replace('secondMedication', 'medication'), parts.get(part, set())) for part in PARTS]
        extra = details.get(claim.get('iri', ''), {})
        claims.append({'claim': action, 'link': graphdb_link(claim['iri']) if claim.get('iri') else '', **extra,
                       'concepts': [{'role': role, 'cui': c, 'name': names.get(c, c), 'link': graphdb_link(CONCEPT + c)}
                                    for role, cs in roles for c in sorted(cs)]})
    members = fact.get('member_of', set())
    drawn = lambda path: [{'cui': c, 'name': names.get(c, c), 'link': graphdb_link(CONCEPT + c)} for c in path]
    paths = [drawn(path) for request, path in fact['paths'].items() if len(path) > 1 and request not in members]
    member_paths = [drawn(path) for request, path in fact['paths'].items() if len(path) > 1 and request in members]
    statement = fact.get('statement', {})
    return {'claims': sorted(claims, key=lambda x: x['claim']), 'paths': paths,
            **({'member_paths': member_paths} if member_paths else {}),
            'guideline_link': graphdb_link(statement['guideline_iri']) if statement.get('guideline_iri') else ''}


# ---- run ---------------------------------------------------------------------------------------------------------------------

def run(request, names, similar=None, query=sparql, labels=None, total=None, lay=None, confirmed=None):
    """Part 1 for one request. Guessed concepts (any method but 'name') are used only when the patient confirmed them:
    with `confirmed` None and a guess found, nothing is queried and the record asks back (status 'ask_back', with the
    guesses as 'candidates'); `confirmed` is the list of guessed concepts the patient picked ([] = none of them)."""
    sent = []

    def recorded(text):
        sent.append(text)
        return query(text)
    found = find_concepts(request, names, similar, lay)
    sure = [c for c in found if c['method'] == 'name']
    guesses = [c for c in found if c['method'] != 'name']
    if guesses and confirmed is None:
        shown = names_of({c['cui'] for c in found}, query)
        return {'request': request, 'status': 'ask_back',
                'concepts': [{**c, 'name': shown.get(c['cui'], '')} for c in sure],
                'candidates': [{**c, 'name': shown.get(c['cui'], '') or c.get('matched', '')} for c in guesses]}
    picked = set(confirmed or [])
    concepts = sure + [{**c, 'confirmed': True} for c in guesses if c['cui'] in picked]
    asked = asks_what_is(request, request_tokens(request, names), concepts)
    if asked:
        return what_is(request, asked, concepts, recorded, sent, query)
    cuis = [c['cui'] for c in concepts]
    members = set()
    reached, claims = walk(cuis, recorded, members)
    statements = statements_of({c['fact'] for c in claims.values()}, recorded)
    weight = specificity(reached, claims, total or claim_total(query))
    facts = facts_of(reached, claims, statements, weight, narrower_of(cuis, recorded))
    for fact in facts.values():   # reached through one of a class's drugs (shown as "class -> has drug -> drug")
        fact['member_of'] = {r for r, path in fact['paths'].items() if len(path) == 2 and tuple(path) in members}
    funnel = {}
    chosen = choose(facts, weight=weight, stats=funnel)
    defined = definitions_of(cuis, recorded)
    fact_terms = term_rows({k for k, _ in chosen}, recorded) if USE_TERMS else {}
    shown = set(cuis) | {c for hits in reached.values() for _, path in hits for c in path}
    shown |= {c for _, f in chosen for claim in f['claims'] for part in claim['parts'].values() for c in part}
    shown |= {c for d in fact_terms.values() for c in d}
    concept_names = names_of(shown, query)
    labels = labels if labels is not None else labels_of(CLAIM_TYPES, query)
    details = details_of({c['iri'] for _, f in chosen for c in f['claims'] if c.get('iri')}, query)
    return {
        'request': request,
        'concepts': [{**c, 'name': concept_names.get(c['cui'], ''), 'weight': round(weight.get(c['cui'], 0.0), 3), 'claims_at': [
            {'cui': cui, 'name': concept_names.get(cui, ''), 'path': path} for cui, path in reached.get(c['cui'], [])]}
            for c in concepts],
        'claims_found': len(claims),
        'statements_found': len(facts),
        'funnel': {'claims_found': len(claims), 'statements': len(facts), **funnel},
        'queries': shown_queries(sent),
        'definitions': [{'cui': c, 'name': concept_names.get(c, ''), **defined[c]} for c in cuis if c in defined],
        'facts': [{'fact': k, 'text': fact_text(v, concept_names, labels), 'statement': v['statement']['text'],
                   'levels': sorted(v['statement']['levels']), 'recommendation': v['statement']['recommendation'],
                   'classes': sorted(v['statement']['classes']), 'pages': sorted(v['statement']['pages'], key=int),
                   'guideline': v['statement']['guideline'], 'joins': sorted(v['joins']), 'hops': v['hops'],
                   'terms': terms_of(v['statement']['text'], fact_terms.get(k, {}), concept_names),
                   'graph': {**fact_graph(v, concept_names, labels, details), 'link': graphdb_link(k)}}
                  for k, v in chosen],
    }


def what_is(request, asked, concepts, recorded, sent, query):
    """Part 1 for a "what is X?" question: only X's definition and where it comes from, no guideline facts (the fact
    ranking answers what to do about X, not what X is). Part 2 decides whether the definition may be spoken."""
    defined = definitions_of([asked['cui']], recorded)
    concept_names = names_of({c['cui'] for c in concepts}, query)
    return {'request': request, 'question_type': 'definition',
            'concepts': [{**c, 'name': concept_names.get(c['cui'], ''), 'claims_at': []} for c in concepts],
            'definition_of': {'cui': asked['cui'], 'name': concept_names.get(asked['cui'], ''), 'words': asked['words'],
                              **defined.get(asked['cui'], {})},
            'claims_found': 0, 'statements_found': 0, 'funnel': None, 'queries': shown_queries(sent), 'definitions': [],
            'facts': []}


def summary_line(name, record):
    if record.get('status') == 'ask_back':
        return f'| {name} | asks back: {", ".join(c["name"] for c in record["candidates"])} | | | | | |'
    concepts = ', '.join(f'{c["name"] or c["words"]}' + ('' if c['method'] == 'name' else f' ~{c["score"]}')
                         + ('' if c['claims_at'] else ' [no claims]') for c in record['concepts'])
    graded = sum(1 for f in record['facts'] if f['classes'])
    rec = sum(1 for f in record['facts'] if f['recommendation'])
    via = sum(1 for f in record['facts'] if f['hops'] > 0)
    return (f'| {name} | {concepts or "—"} | {record["claims_found"]} | {len(record["facts"])} | {rec} | {graded} | {via} |')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', nargs='*', default=[], help='Ruler topic ids (default: all)')
    parser.add_argument('--name', help='Name for a topic given with --request')
    parser.add_argument('--request')
    parser.add_argument('--rebuild-names', action='store_true', help='Read the name index from GraphDB again')
    parser.add_argument('--no-similar', action='store_true', help='Skip the meaning look-up for spelling variants')
    parser.add_argument('--output', default=str(OUT))
    args = parser.parse_args()

    names = load_names(args.rebuild_names)
    similar = None if args.no_similar else MeaningLookup(names)
    lay = load_lay_names(names)
    ruler = {e['id']: e['request'] for e in json.loads(RULER.read_text(encoding='utf-8'))} if RULER.exists() else {}  # example topics, kept local
    topics = [(n, ruler[n]) for n in (args.only or ([] if args.request else sorted(ruler)))]
    if args.request:
        topics.append((args.name or 'request', args.request))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    labels = labels_of(CLAIM_TYPES)
    total = claim_total()
    lines = ['| topic | concepts found | claims + readings | facts kept | recommendations | graded | via broader |',
             '|---|---|---|---|---|---|---|']
    for name, request in topics:
        record = run(request, names, similar, labels=labels, total=total, lay=lay)
        (out / f'{name}.json').write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf-8')
        lines.append(summary_line(name, record))
        print(lines[-1], flush=True)
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'written to {out}')


if __name__ == '__main__':
    main()
