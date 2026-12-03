"""Stage 7 of our own guideline graph (agreed 2026-11-09, layers added 2026-11-10): the linked facts become an RDF graph in the
group's ontology (ontology.ttl in DigiStrucMed, Steffan's branch), made by SDM-RDFizer from RML mappings, as in Steffan's step 5.
Like Steffan's final graph, it is one N-Quads file in which every statement sits in the named graph of its layer:
  facts          the facts in the group's ontology (English and German), their guidelines, concepts and drug relations
  pages          all 2,780 pages of the 204 documents with their text and language, and the page each fact is on
  bridges        which of Steffan's text units each table-unit fact comes from
  mentions       each matched term as a mention: exact words, character positions, the concept that counts, every candidate
  codes          the MeSH, RxNorm and LOINC codes of each concept, with their names (MeSH also in German)
  page-concepts  which concepts each page names, and with how many mentions
  level4         what gpt-oss-20b read in each fact (build_level4.py): entities with their head concept, recommendations
                 (for or against what, for whom, how strongly) and relations; TREATS as the group's ex:Treats and
                 CAUSES_ADVERSE_EVENT as ex:AdverseEvent where both ends have a concept. Model-made: the run says how
  legacy-source  Steffan's 539 table units as delivered (the per-unit files); the only change is a bare % in an IRI
                 written %25, which GraphDB requires (valid_iris)
  ontology       our ontology (ontology/digilearn.ttl): finer classes under the group's, each class and property explained
  group-ontology the group's ontology.ttl, unchanged, so one import brings every class's meaning
 A prepare: the stage-5 tables (data/page-facts/links) become one CSV per class and layer (data/page-facts/kg/tables)
 B map:     kg_mappings/<layer>.rml.ttl says which column becomes which class and property
 C run:     SDM-RDFizer once per layer into data/page-facts/kg/layers/<layer>.nt; all layers together in guideline_kg.nq
 D check:   rdflib reads every layer back; counts, texts exactly as written, and a few questions
Our kinds of concept -> the group's classes: disorder -> Condition, drug -> Drug, treatment procedure and device -> Therapy,
test, lab procedure and measure -> Assessment. Food, behaviour and body part have no class, so they stay UMLS concepts only.
The group's terms come first; what the ontology has no term for goes under our own prefix dl:. The ontology file is not changed.
Since 2026-11-12 our ontology adds finer classes: every fact is a dl:GuidelineStatement and either an ex:Recommendation or a
dl:Explanation; conditions are dl:Disease or dl:Symptom; therapies dl:Device or dl:Procedure; assessments dl:RiskScore, dl:Test
or dl:Measurement; NYHA and Killip classes ex:Stage; assertions against or to stop something dl:Caution, to monitor dl:Monitoring;
INTERACTS_WITH relations dl:Interaction; DOSE entities dl:Dose. dl:factKind says prose, table row or table unit.
Which drug treats what comes only from the level4 layer, so it is as good as the model's reading (see the quality tests).
The graph holds UMLS names, so it stays on this laptop (GALLM is not in Git).
Run with the separate tool environment (SDM-RDFizer, rdflib), from the thesis repo root:
  ../kg-tools-venv/Scripts/python.exe GALLM/build_kg.py"""
import collections
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

try:
    from .rubbish import left_out
except ImportError:  # run as a script: ../kg-tools-venv/Scripts/python.exe GALLM/build_kg.py
    from rubbish import left_out

HOME = Path(__file__).resolve().parents[2]
FACTS = Path('GALLM/data/page-facts')
LINKS = FACTS / 'links'
OUT = FACTS / 'kg'
TABLES = OUT / 'tables'
LAYER_FILES = OUT / 'layers'
MAPPINGS = Path(__file__).with_name('kg_mappings')
OUR_ONTOLOGY = Path(__file__).with_name('ontology') / 'digilearn.ttl'  # our classes, each explained (2026-11-12)
GROUP_ONTOLOGY = Path(__file__).resolve().parents[2] / 'digistructmed-steffan' / 'ontology.ttl'  # the group's, unchanged
UNITS = Path('GuideLineKG/03-json-knowledge-graph/output_json/per_unit')
SOURCE = HOME / 'mhh-data'
META = HOME / 'umls-2026AB' / '2026AB' / 'META'
RESOURCE = 'http://digistructmed.org/digilearn/resource/'
ONTOLOGY = 'http://digistructmed.org/ontology/'
TERMS = 'http://digistructmed.org/digilearn/terms/'
GRAPH = 'http://digistructmed.org/digilearn/graph/'
LEVEL4 = FACTS / 'level4'
LAYERS = ('facts', 'pages', 'bridges', 'mentions', 'codes', 'page-concepts')  # and level4 once its annotations exist
CONFIG = '''[datasets]
number_of_datasets: 1
output_folder: {out}
all_in_one_file: no
remove_duplicate: yes
enrichment: yes
ordered: no
output_format: n-triples
name: {name}

[dataset1]
name: {name}
mapping: {mapping}
'''

# SDM-RDFizer 4.7.5 turns a double quote in a value into a single quote and then escapes every single quote wrongly, so
# "patient's" came out as patient\'s (found on 2026-11-09 in the first run). It also drops a value spelled None, nan, N/A or
# NULL. Quote marks and line breaks therefore go through it as private-use characters, those four values get a marker, and
# everything is put back in the N-Triples file afterwards, which keeps every text exactly as written.
QUOTES = {'"': '', "'": '', '\n': '', '\r': ''}
KEEP = ''
# and, where it reads a table with pandas, every value pandas takes as missing (2026-11-17: the phrase "NA" lost its words)
DROPPED_BY_RDFIZER = {'None', 'nan', 'N/A', 'NULL', 'NA', 'n/a', 'NaN', '-NaN', '-nan', 'null', '<NA>', '#N/A', '#N/A N/A', '#NA',
                      '-1.#IND', '-1.#QNAN', '1.#IND', '1.#QNAN'}
AS_NTRIPLES = {'': '\\"', '': "'", '': '\\n', '': '\\r', KEEP: ''}


def protect(value):
    value = str(value)
    assert not any(c in value for c in (*QUOTES.values(), KEEP)), value
    for character, stand_in in QUOTES.items():
        value = value.replace(character, stand_in)
    return KEEP + value if value in DROPPED_BY_RDFIZER else value


def unprotect(value):
    for character, stand_in in QUOTES.items():
        value = value.replace(stand_in, character)
    return value.replace(KEEP, '')


def restore_quotes(ntriples):
    """The stand-ins back as N-Triples writes them inside a literal: \\", ', \\n and \\r."""
    for stand_in, written in AS_NTRIPLES.items():
        ntriples = ntriples.replace(stand_in, written)
    return ntriples


def as_quad(line, graph):
    """One N-Triples line as an N-Quads line in the named graph."""
    line = line.strip()
    return line[:-1].rstrip() + f' <{graph}> .\n' if line and not line.startswith('#') else ''


def classes_of(kinds, types):
    """The group's classes for one concept, from our kinds and its UMLS semantic types. A procedure is a Therapy when UMLS
    calls it therapeutic (T061) and an Assessment when diagnostic or a lab procedure (T060, T059): polysomnography is a test.
    A class, stage or score (NYHA Class II) is the ontology's Stage, never a Condition (2026-11-12)."""
    classes = set()
    if 'disorder' in kinds:
        classes.add('condition')
    if 'stage' in kinds:
        classes.add('stage')
    if 'drug' in kinds:
        classes.add('drug')
    if 'device' in kinds or 'T061' in types:
        classes.add('therapy')
    if 'measure' in kinds or types & {'T059', 'T060'}:
        classes.add('assessment')
    return classes


DISEASE_TYPES = {'T019', 'T020', 'T037', 'T046', 'T047', 'T048', 'T049', 'T050', 'T190', 'T191'}  # diseases, disorders, injuries...
SYMPTOM_TYPES = {'T184', 'T033'}  # sign or symptom, finding
SCORE = re.compile(r'\bscore\b', re.I)
RECOMMENDS = re.compile(r'\b(?:is|are) (?:not )?(?:recommended|indicated|contraindicated)\b|\bshould\b|\bmust\b|\bmay be considered\b|'
                        r'\b(?:is|may be) reasonable\b|\bnot recommended\b|\bavoid(?:ed|ing)?\b|\bconsider\b', re.I)


def our_classes(classes, kinds, types, name):
    """Our ontology's finer classes (ontology/digilearn.ttl) for a concept with the group's classes: a condition is a Disease or
    a Symptom by its UMLS types ("Decreased body weight" is a finding), a therapy a Device or a Procedure, an assessment a
    RiskScore (a score), a Test (diagnostic or lab procedure) or a Measurement (a clinical attribute such as ejection fraction)."""
    ours = set()
    if 'condition' in classes:
        ours.add('Symptom' if types & SYMPTOM_TYPES and not types & DISEASE_TYPES else 'Disease')
    if 'therapy' in classes:
        ours |= ({'Device'} if 'device' in kinds else set()) | ({'Procedure'} if 'T061' in types else set())
    if 'assessment' in classes:
        ours.add('RiskScore' if SCORE.search(name) else 'Test' if types & {'T059', 'T060'} else 'Measurement')
    return ours


def is_recommendation(fact, read_as_one):
    """Whether a guideline statement recommends something (ex:Recommendation) or only explains (dl:Explanation): it has a grade,
    the model read a recommendation in it, or its words recommend ("is recommended", "should", "avoid", "consider")."""
    return bool(fact['class'].strip('-; ') or read_as_one or RECOMMENDS.search(fact['text']))


STAGE_SCHEMES = (('new york heart association', 'NYHA'), ('killip', 'Killip'), ('canadian cardiovascular society', 'CCS'),
                 ('ctcae', 'CTCAE'))


def stage_details(cui, name):
    """ex:stageScheme and ex:stageLevel of a stage, when its name gives them: "New York Heart Association Class III/IV" is NYHA,
    level III/IV. Only what is there: "Calcium score" has neither."""
    scheme = next((short for words, short in STAGE_SCHEMES if words in name.lower()), '')
    level = re.search(r'\b((?:IV|I{1,3})(?:/(?:IV|I{1,3}))?|\d+)\s*$', name)
    return ([{'cui': cui, 'property': 'stageScheme', 'value': scheme}] if scheme else []) + \
           ([{'cui': cui, 'property': 'stageLevel', 'value': level.group(1)}] if level else [])


def turned_round(relations):
    """UMLS gives a relation of the second concept to the first (MRREL: CUI1, RELA, CUI2 means CUI2 RELA CUI1), and stage 5
    saved them as cui, relation, related_cui. So the row "metoprolol succinate, has_form, metoprolol" reads
    "metoprolol has_form metoprolol succinate"."""
    return [{'subject_cui': r['related_cui'], 'relation': r['relation'], 'object_cui': r['cui']} for r in relations]


def grade_rows(fact_id, classes, levels):
    """One row per grade as the guideline writes it ("IIa", "B-NR", "III: Harm"); a lone "-" is no grade."""
    return ([{'fact_id': fact_id, 'grade': 'classOfRecommendation', 'value': v} for v in classes.split(';') if v.strip('- ')]
            + [{'fact_id': fact_id, 'grade': 'levelOfEvidence', 'value': v} for v in levels.split(';') if v.strip('- ')])


def mention_rows(link):
    """One mention and its link set from a stage-5 link: the concept that counts, and every candidate in rank order with how
    many vocabularies give the words to it."""
    mention_id = f"{link['fact_id']}_{link['start']}"
    ranked = [c.rsplit(':', 1) for c in link['candidates'].split(';')]
    record = {'rule': 'the concept most vocabularies give these words to, then the kind of concept', 'method': link['method'],
              'candidates': [{'cui': c, 'vocabularies': int(n), 'rank': i + 1} for i, (c, n) in enumerate(ranked)]}
    mention = {'mention_id': mention_id, 'fact_id': link['fact_id'], 'surface': link['term'], 'start': link['start'],
               'end': link['end'], 'method': link['method'], 'status': 'only_candidate' if len(ranked) == 1 else 'rule_choice',
               'cui': link['cui'], 'record': json.dumps(record, ensure_ascii=False)}
    return mention, [{'mention_id': mention_id, 'cui': c} for c, _ in ranked]


def read(name, folder=LINKS):
    with (folder / name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


CLASS_OF_TYPE = {'MEDICATION': 'drug', 'PROCEDURE_OR_INTERVENTION': 'therapy', 'DEVICE': 'therapy', 'CONDITION_OR_FINDING': 'condition',
                 'ADVERSE_EVENT': 'condition', 'TEST_OR_MEASUREMENT': 'assessment'}
ROLE_PROPERTIES = {'target': 'hasTarget', 'population': 'hasPopulation', 'condition': 'hasCondition', 'outcome': 'hasOutcome',
                   'exception': 'hasException'}
LEVEL4_FIELDS = {'level4_entities.csv': ['entity_id', 'fact_id', 'text', 'start', 'end'], 'level4_entity_types.csv': ['entity_id', 'type'],
                 'level4_entity_mentions.csv': ['entity_id', 'mention_id'], 'level4_entity_concepts.csv': ['entity_id', 'cui'],
                 'level4_assertions.csv': ['assertion_id', 'fact_id', 'status', 'operation', 'direction', 'force', 'trigger'],
                 'level4_assertion_roles.csv': ['assertion_id', 'role', 'entity_id'],
                 'level4_relations.csv': ['relation_id', 'fact_id', 'subject', 'predicate', 'object', 'negated', 'certainty'],
                 'level4_treats.csv': ['treats_id', 'condition_cui'], 'level4_treats_drugs.csv': ['treats_id', 'cui'],
                 'level4_treats_therapies.csv': ['treats_id', 'cui'], 'level4_adverse_events.csv': ['cui', 'name'],
                 'level4_drug_adverse_events.csv': ['drug_cui', 'cui'], 'level4_fact_adverse_events.csv': ['fact_id', 'cui'],
                 'level4_runs.csv': ['run_id', 'model', 'reasoning', 'prompt_sha1', 'dates'],
                 'level4_assertion_classes.csv': ['assertion_id', 'class'], 'level4_relation_classes.csv': ['relation_id', 'class'],
                 'level4_entity_classes.csv': ['entity_id', 'class']}


def head_concept(entity, mentions, classes):
    """The UMLS concept an annotated entity stands for: of the mentions inside its words, the longest whose concept has the
    class its type asks for (a MEDICATION wants a drug), else the longest of any class; on a tie the later one, as the head
    of an English noun phrase comes last ("persistent second-degree AV block"). None when no mention lies inside."""
    inside = [m for m in mentions if int(m['start']) >= entity['start'] and int(m['end']) <= entity['end']]
    wanted = [m for m in inside if CLASS_OF_TYPE.get(entity['type']) in classes.get(m['cui'], ())]
    best = max(wanted or inside, key=lambda m: (int(m['end']) - int(m['start']), int(m['start'])), default=None)
    return best['cui'] if best else None


def level4_tables(annotations, mentions, classes, name, run):
    """The level4 layer's tables from build_level4's annotations: entities with their type, the mentions inside them and their
    head concept; recommendations with their roles; relations. A TREATS relation also becomes the group's ex:Treats and a
    CAUSES_ADVERSE_EVENT one an ex:AdverseEvent, but only when it is not negated and both ends have a concept of the right
    class (a drug or therapy treats a condition; a drug has an adverse event); otherwise it stays a relation between words."""
    mentions_of = collections.defaultdict(list)
    for m in mentions:
        mentions_of[m['fact_id']].append(m)
    t = {file: [] for file in LEVEL4_FIELDS}
    entities, types, inside, concept_of = {}, set(), set(), {}
    assertions, relations = collections.Counter(), collections.Counter()
    adverse, drug_adverse, fact_adverse = {}, set(), set()
    for a in annotations:
        fid = a['fact_id']
        ids = {}
        for e in a['entities']:
            eid = f"{fid}_{e['start']}_{e['end']}"
            ids[e['id']] = eid
            types.add((eid, e['type']))
            if eid not in entities:
                entities[eid] = {'entity_id': eid, 'fact_id': fid, 'text': e['text'], 'start': e['start'], 'end': e['end']}
                if e['type'] == 'DOSE':
                    t['level4_entity_classes.csv'].append({'entity_id': eid, 'class': 'Dose'})
                inside.update((eid, f"{fid}_{m['start']}") for m in mentions_of[fid]
                              if int(m['start']) >= e['start'] and int(m['end']) <= e['end'])
            concept_of.setdefault(eid, head_concept(e, mentions_of[fid], classes))
        s = a['assertion']
        if s:
            aid = f'{fid}_a{assertions[fid]}'
            assertions[fid] += 1
            t['level4_assertions.csv'].append({'assertion_id': aid, 'fact_id': fid, 'status': s['status'], 'operation': s.get('operation', ''),
                                               'direction': s.get('direction', ''), 'force': s.get('force', ''), 'trigger': s.get('trigger', '')})
            t['level4_assertion_roles.csv'] += [{'assertion_id': aid, 'role': ROLE_PROPERTIES[role], 'entity_id': ids[i]}
                                                for role in ROLE_PROPERTIES for i in s.get(role, [])]
            if s.get('direction') == 'AGAINST' or s.get('operation') == 'DISCONTINUE':  # do not, avoid, stop
                t['level4_assertion_classes.csv'].append({'assertion_id': aid, 'class': 'Caution'})
            if s.get('operation') == 'MONITOR':
                t['level4_assertion_classes.csv'].append({'assertion_id': aid, 'class': 'Monitoring'})
        for r in a['relations']:
            rid = f'{fid}_r{relations[fid]}'
            relations[fid] += 1
            subject, obj = ids[r['subject']], ids[r['object']]
            t['level4_relations.csv'].append({'relation_id': rid, 'fact_id': fid, 'subject': subject, 'predicate': r['predicate'],
                                              'object': obj, 'negated': str(r['negated']).lower(), 'certainty': r['certainty']})
            if r['predicate'] == 'INTERACTS_WITH':
                t['level4_relation_classes.csv'].append({'relation_id': rid, 'class': 'Interaction'})
            doer, target = concept_of[subject], concept_of[obj]
            if r['negated'] or not doer or not target:
                continue
            if r['predicate'] == 'TREATS' and 'condition' in classes.get(target, ()):
                kind = 'drug' if 'drug' in classes.get(doer, ()) else 'therapy' if 'therapy' in classes.get(doer, ()) else None
                if kind:
                    t['level4_treats.csv'].append({'treats_id': rid, 'condition_cui': target})
                    t[f"level4_treats_{'drugs' if kind == 'drug' else 'therapies'}.csv"].append({'treats_id': rid, 'cui': doer})
            elif r['predicate'] == 'CAUSES_ADVERSE_EVENT' and 'condition' in classes.get(target, ()):  # a harm is an illness or
                # symptom: until 2026-11-12 any concept passed, so "Breast Feeding" and "Local Anesthetics" were adverse events
                adverse[target] = name(target)
                fact_adverse.add((fid, target))
                if 'drug' in classes.get(doer, ()):
                    drug_adverse.add((doer, target))
    t['level4_entities.csv'] = list(entities.values())
    t['level4_entity_types.csv'] = [{'entity_id': e, 'type': k} for e, k in sorted(types)]
    t['level4_entity_mentions.csv'] = [{'entity_id': e, 'mention_id': m} for e, m in sorted(inside)]
    t['level4_entity_concepts.csv'] = [{'entity_id': e, 'cui': c} for e, c in sorted(concept_of.items()) if c]
    t['level4_adverse_events.csv'] = [{'cui': c, 'name': n} for c, n in sorted(adverse.items())]
    t['level4_drug_adverse_events.csv'] = [{'drug_cui': d, 'cui': c} for d, c in sorted(drug_adverse)]
    t['level4_fact_adverse_events.csv'] = [{'fact_id': f, 'cui': c} for f, c in sorted(fact_adverse)]
    t['level4_runs.csv'] = [run]
    return t


def unit_text(text):
    """As link_concepts.unit_text: without the backslash Steffan's files keep before some apostrophes (patient\\'s)."""
    return text.replace("\\'", "'")


def unit_files(document_of_sha):
    """Steffan's per-unit files: each unit's guideline (the file names its PDF by sha256), the pages it spans (from its block
    ids, pb_<sha256>_p<page>_g<block>) and its text units by their text, as grounded_pipeline.read_unit_file reads them."""
    found = {}
    for path in sorted(UNITS.glob('*.nt')):
        text = path.read_text(encoding='utf-8')
        sha = re.search(r'documentSha256> "([0-9a-f]{64})"', text)
        blocks = sorted(set(re.findall(r'physicalBlockId> "pb_([0-9a-f]{64})_p(\d+)_g', text)))
        text_units = {}
        for iri, literal in re.findall(r'^<([^>]+)> <[^>]*verbatimText> "((?:[^"\\]|\\.)*)"', text, re.M):
            try:
                text_units.setdefault(unit_text(re.sub(r'\s+', ' ', json.loads('"' + literal + '"')).strip()), iri)
            except ValueError:
                pass
        found[path.name] = {'guideline': document_of_sha.get(sha.group(1), 'pdf-' + sha.group(1)[:12]) if sha else 'unknown',
                            'pages': [f'{s}_p{n}' for s, n in blocks], 'text_units': text_units}
    return found


def semantic_types(cuis):
    types = collections.defaultdict(set)
    with (META / 'MRSTY.RRF').open(encoding='utf-8') as f:
        for line in f:
            cui, tui = line.split('|', 2)[:2]
            if cui in cuis:
                types[cui].add(tui)
    return types


def prepare():
    """Stage A: the tables the mappings read, with counts. What rubbish.left_out names (reference titles, disclosure rows,
    sentences cut off, the interview study) is not a fact of the graph; its page stays in the pages layer."""
    facts, links, concepts, codes = read('facts.csv'), read('fact_concepts.csv'), read('concepts.csv'), read('concept_codes.csv')
    why_out = collections.Counter(filter(None, (left_out(f) for f in facts)))
    facts = [f for f in facts if not left_out(f)]
    kept = {f['fact_id'] for f in facts}
    links = [x for x in links if x['fact_id'] in kept]
    pages = [json.loads(line) for line in (FACTS / 'pages.jsonl').read_text(encoding='utf-8').splitlines()]
    page_of = {(p['document'], p['page']): p['page_id'] for p in pages}
    page_ids = {p['page_id'] for p in pages}
    documents = {}
    for p in pages:
        d = documents.setdefault(p['document'], {'sha256': p['document_sha256'], 'year': '', 'doc_type': p['doc_type']})
        d['year'] = d['year'] or str(p['year'] or '')
    units = unit_files({d['sha256']: key for key, d in documents.items()})
    guideline = {f['fact_id']: f['document'] if f['source'] == 'page' else units.get(f['document'], {}).get('guideline', 'unknown')
                 for f in facts}
    for g in set(guideline.values()) - set(documents):
        documents[g] = {'sha256': '', 'year': '', 'doc_type': 'professional'}
    on_page, bridges = [], []
    for f in facts:
        if f['source'] == 'page':
            ids = [page_of.get((f['document'], int(f['page'])))]
        else:
            unit = units.get(f['document'], {})
            ids = unit.get('pages', [])
            if f['text'] in unit.get('text_units', {}):
                bridges.append({'fact_id': f['fact_id'], 'text_unit': unit['text_units'][f['text']]})
        on_page += [{'fact_id': f['fact_id'], 'page_id': p} for p in ids if p in page_ids]
    names = {c['cui']: c['name'] for c in concepts}
    terms = collections.defaultdict(collections.Counter)
    for x in links:
        terms[x['cui']][x['term']] += 1
    name = lambda cui: names.get(cui) or (terms[cui].most_common(1)[0][0] if terms[cui] else '')
    kinds = {c['cui']: set(filter(None, c['kinds'].split(';'))) for c in concepts}
    linked = sorted({x['cui'] for x in links})
    types = semantic_types(set(linked))
    classes = {cui: classes_of(kinds.get(cui, set()), types[cui]) for cui in linked}
    for cui in linked:  # a score is how to assess risk, not how severe an illness is: Assessment (dl:RiskScore), not Stage
        if 'stage' in classes[cui] and SCORE.search(name(cui)):
            classes[cui] = (classes[cui] - {'stage'}) | {'assessment'}
    finer = {cui: our_classes(classes[cui], kinds.get(cui, set()), types[cui], name(cui)) for cui in linked}
    annotations = ([json.loads(line) for line in (LEVEL4 / 'annotations.jsonl').read_text(encoding='utf-8').splitlines()]
                   if (LEVEL4 / 'annotations.jsonl').exists() else [])
    read_as_recommendation = {a['fact_id'] for a in annotations if (a.get('assertion') or {}).get('status') == 'PRESENT'}
    recommends = {f['fact_id']: is_recommendation(f, f['fact_id'] in read_as_recommendation) for f in facts}
    pairs = sorted({(x['fact_id'], x['cui']) for x in links})
    mentions, candidates = [], []
    for x in links:
        mention, ranked = mention_rows(x)
        mentions.append(mention)
        candidates += ranked
    assert len({m['mention_id'] for m in mentions}) == len(mentions), 'two mentions start at the same place'
    text_of = {f['fact_id']: f['text'] for f in facts}
    misplaced = sum(1 for m in mentions if text_of[m['fact_id']][int(m['start']):int(m['end'])] != m['surface'])
    pages_of_fact = collections.defaultdict(list)
    for row in on_page:
        pages_of_fact[row['fact_id']].append(row['page_id'])
    page_counts = collections.Counter((p, x['cui']) for x in links for p in pages_of_fact[x['fact_id']])
    code_rows = {}
    for c in codes:
        row = code_rows.setdefault((c['terminology'], c['code']), {'terminology': c['terminology'], 'code': c['code'], 'name': '', 'name_de': ''})
        row['name'] = row['name'] or c['name']
        row['name_de'] = row['name_de'] or c['name_de']
    tables = {
        # facts layer
        'guidelines.csv': [{'guideline_id': g, 'title': re.sub(r'_[0-9a-f]{6,}$', '', g).replace('-', ' ').replace('_', ' '),
                            'year': d['year'], 'doc_type': d['doc_type'], 'sha256': d['sha256']} for g, d in sorted(documents.items())],
        'facts.csv': [{'fact_id': f['fact_id'], 'guideline_id': guideline[f['fact_id']], 'text': f['text'], 'kind': f['kind'],
                       'language': f['language']} for f in facts],
        'fact_pages.csv': [{'fact_id': f['fact_id'], 'page': f['page']} for f in facts if f['page']],
        'fact_sections.csv': [{'fact_id': f['fact_id'], 'section': f['section']} for f in facts if f['section']],
        'fact_grades.csv': [row for f in facts for row in grade_rows(f['fact_id'], f['class'], f['level'])],
        'conditions.csv': [{'cui': c, 'name': name(c)} for c in linked if 'condition' in classes[c]],
        'drugs.csv': [{'cui': c, 'name': name(c)} for c in linked if 'drug' in classes[c]],
        'therapies.csv': [{'cui': c, 'name': name(c), 'therapy_type': t} for c in linked if 'therapy' in classes[c]
                          for t in (['device'] if 'device' in kinds.get(c, ()) else []) + (['procedure'] if 'T061' in types[c] else [])],
        'assessments.csv': [{'cui': c, 'name': name(c)} for c in linked if 'assessment' in classes[c]],
        'stages.csv': [{'cui': c, 'name': name(c)} for c in linked if 'stage' in classes[c]],
        'stage_details.csv': [row for c in linked if 'stage' in classes[c] for row in stage_details(c, name(c))],
        'concepts.csv': [{'cui': c['cui'], 'name': name(c['cui'])} for c in concepts],
        'fact_conditions.csv': [{'fact_id': f, 'cui': c} for f, c in pairs if 'condition' in classes[c]],
        'fact_drugs.csv': [{'fact_id': f, 'cui': c} for f, c in pairs if 'drug' in classes[c]],
        'fact_therapies.csv': [{'fact_id': f, 'cui': c} for f, c in pairs if 'therapy' in classes[c]],
        'fact_assessments.csv': [{'fact_id': f, 'cui': c} for f, c in pairs if 'assessment' in classes[c]],
        'fact_stages.csv': [{'fact_id': f, 'cui': c} for f, c in pairs if 'stage' in classes[c]],
        # our ontology's finer classes (ontology/digilearn.ttl)
        'fact_recommendations.csv': [{'fact_id': f['fact_id']} for f in facts if recommends[f['fact_id']]],
        'fact_explanations.csv': [{'fact_id': f['fact_id']} for f in facts if not recommends[f['fact_id']]],
        'condition_classes.csv': [{'cui': c, 'class': k} for c in linked for k in sorted(finer[c]) if k in ('Disease', 'Symptom')],
        'therapy_classes.csv': [{'cui': c, 'class': k} for c in linked for k in sorted(finer[c]) if k in ('Device', 'Procedure')],
        'assessment_classes.csv': [{'cui': c, 'class': k} for c in linked for k in sorted(finer[c])
                                   if k in ('RiskScore', 'Test', 'Measurement')],
        'fact_other_concepts.csv': [{'fact_id': f, 'cui': c} for f, c in pairs if not classes[c]],
        'drug_relations.csv': turned_round(read('concept_relations.csv')),
        # pages layer: the page text as transcribed, without the blank lines around it
        'pages.csv': [{'page_id': p['page_id'], 'guideline_id': p['document'], 'page': p['page'], 'language': p['language'],
                       'text': (SOURCE / p['path']).read_text(encoding='utf-8').strip()} for p in pages],
        'fact_on_page.csv': on_page,
        # bridges layer
        'fact_text_units.csv': bridges,
        # mentions layer
        'mentions.csv': mentions,
        'mention_candidates.csv': candidates,
        # codes layer
        'codes.csv': list(code_rows.values()),
        'concept_codes.csv': [{'cui': c['cui'], 'terminology': c['terminology'], 'code': c['code']} for c in codes],
        # page-concepts layer
        'page_concepts.csv': [{'link_id': f'{p}_{c}', 'page_id': p, 'cui': c, 'count': n} for (p, c), n in sorted(page_counts.items())],
    }
    level4 = {}
    if annotations:  # the level4 layer, once build_level4.py has run
        known = {f['fact_id'] for f in facts}
        run = json.loads((LEVEL4 / 'run.json').read_text(encoding='utf-8'))
        run = {'run_id': 'level4', 'model': run['model'], 'reasoning': run['reasoning'], 'prompt_sha1': run['prompt_sha1'],
               'dates': ';'.join(run['dates'])}
        level4 = level4_tables([a for a in annotations if a['fact_id'] in known], mentions, classes, name, run)
        tables.update(level4)
        level4 = {'annotations': len(annotations), 'annotations_of_unknown_facts': sum(1 for a in annotations if a['fact_id'] not in known),
                  'entities': len(level4['level4_entities.csv']), 'entities_with_a_concept': len(level4['level4_entity_concepts.csv']),
                  'recommendations': len(level4['level4_assertions.csv']), 'relations': len(level4['level4_relations.csv']),
                  'treats': len(level4['level4_treats.csv']), 'adverse_events': len(level4['level4_adverse_events.csv'])}
    TABLES.mkdir(parents=True, exist_ok=True)
    for file, rows in tables.items():
        with (TABLES / file).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=LEVEL4_FIELDS.get(file) or list(rows[0].keys()))
            writer.writeheader()
            writer.writerows({key: protect(value) for key, value in row.items()} for row in rows)
    page_facts = [f for f in facts if f['source'] == 'page']
    unit_facts = [f for f in facts if f['source'] != 'page']
    on_page_facts = {row['fact_id'] for row in on_page}
    return {'rows': {file: len(rows) for file, rows in tables.items()},
            'table_units_without_a_guideline': sum(1 for f in unit_facts if guideline[f['fact_id']].startswith(('pdf-', 'unknown'))),
            'page_facts_without_a_page': sum(1 for f in page_facts if f['fact_id'] not in on_page_facts),
            'table_unit_facts_without_a_page': sum(1 for f in unit_facts if f['fact_id'] not in on_page_facts),
            'table_unit_facts_without_a_text_unit': len(unit_facts) - len(bridges),
            'mentions_whose_position_misses_their_words': misplaced, 'facts_left_out': dict(why_out), 'level4': level4}


def run_rdfizer(layer):
    """Stage C: SDM-RDFizer in its own process per layer, from the tables folder (the mappings name their sources by file name),
    with UTF-8 on, as Steffan's run_rdfizer_batch.py does: on Windows it otherwise writes the cp1252 code page."""
    LAYER_FILES.mkdir(parents=True, exist_ok=True)
    config = LAYER_FILES / f'{layer}.ini'
    mapping = (MAPPINGS / f'{layer}.rml.ttl').resolve().as_posix()
    config.write_text(CONFIG.format(out=LAYER_FILES.resolve().as_posix(), name=layer, mapping=mapping), encoding='utf-8')
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    done = subprocess.run([sys.executable, '-m', 'rdfizer', '-c', str(config.resolve())], cwd=TABLES, env=env,
                          capture_output=True, text=True, encoding='utf-8', errors='replace')
    (LAYER_FILES / f'{layer}.log').write_text(done.stdout + done.stderr, encoding='utf-8')
    graph_file = LAYER_FILES / f'{layer}.nt'
    if done.returncode or not graph_file.exists():
        raise SystemExit(f'SDM-RDFizer failed on {layer} (exit {done.returncode}); see {LAYER_FILES / (layer + ".log")}')
    graph_file.write_text(restore_quotes(graph_file.read_text(encoding='utf-8')), encoding='utf-8')
    return graph_file


TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|<([^>]*)>')  # a literal (left alone) or an IRI
BARE_PERCENT = re.compile(r'%(?![0-9A-Fa-f]{2})')
NOT_IN_IRI = re.compile(r'[\x00-\x20<>"{}|^`\\]')


def valid_iris(line):
    """A bare % inside an IRI written as %25, as IRIs require. Steffan's units have one in 2,130 IRIs ("10%" in an entity
    name); rdflib reads them, but GraphDB stops the import with "Invalid IRI value" (2026-11-12). Literals stay as written."""
    return TOKEN.sub(lambda m: m.group(0) if m.group(1) is None else '<' + BARE_PERCENT.sub('%25', m.group(1)) + '>', line)


def bad_iri(line):
    """The first IRI in the line that a strict store such as GraphDB rejects, or None."""
    for m in TOKEN.finditer(line):
        if m.group(1) is not None and (NOT_IN_IRI.search(m.group(1)) or BARE_PERCENT.search(m.group(1))):
            return m.group(1)
    return None


def merge(layer_files):
    """All layers and Steffan's 539 units (his per-unit files, each statement once) in one N-Quads file, each in its named graph.
    The only change to his statements is valid_iris. Every IRI written is checked, so a bad one stops the build."""
    counts, bad = {}, []

    def write(quad):
        if bad_iri(quad):
            bad.append(quad)
        out.write(quad)
    with (OUT / 'guideline_kg.nq').open('w', encoding='utf-8', newline='\n') as out:
        for layer, path in layer_files.items():
            counts[layer] = 0
            with path.open(encoding='utf-8') as f:
                for line in f:
                    quad = as_quad(line, GRAPH + layer)
                    if quad:
                        write(quad)
                        counts[layer] += 1
        legacy = sorted({valid_iris(line.strip()) for path in sorted(UNITS.glob('*.nt')) for line in path.open(encoding='utf-8')
                         if line.strip() and not line.startswith('#')})
        for line in legacy:
            write(as_quad(line, GRAPH + 'legacy-source'))
        counts['legacy-source'] = len(legacy)
        import rdflib
        for layer, path in (('ontology', OUR_ONTOLOGY), ('group-ontology', GROUP_ONTOLOGY)):  # so one import brings the meanings
            lines = sorted(rdflib.Graph().parse(path, format='turtle').serialize(format='nt').splitlines())
            for line in filter(None, lines):
                write(as_quad(line, GRAPH + layer))
            counts[layer] = len(list(filter(None, lines)))
    if bad:
        raise SystemExit(f'{len(bad)} statements have an IRI GraphDB would reject, e.g. {bad_iri(bad[0])}')
    return counts


QUESTIONS = {
    'Facts that mention obstructive sleep apnea': '''
        SELECT ?text ?guideline ?page WHERE {
          ?c ex:containsCondition <%scondition/C0520679> ; ex:containsRecommendation ?f ; ex:containsGuideline ?g .
          ?f ex:recommendationText ?text . ?g ex:guidelineId ?guideline . OPTIONAL { ?f dl:page ?page } }''' % RESOURCE,
    'Forms of metoprolol (UMLS drug relations)': '''
        SELECT ?name WHERE { <%sconcept/C0025859> dl:has_form ?x . ?x ex:conceptName ?name }''' % RESOURCE,
    'Class I facts that mention dapagliflozin': '''
        SELECT ?text ?level WHERE {
          ?d ex:agentName ?n . FILTER(LCASE(STR(?n)) = "dapagliflozin")
          ?c ex:containsDrug ?d ; ex:containsRecommendation ?f .
          ?f dl:classOfRecommendation "I" ; ex:recommendationText ?text . OPTIONAL { ?f dl:levelOfEvidence ?level } }''',
    'Pages that name obstructive sleep apnea most often': '''
        SELECT ?guideline ?number ?count WHERE {
          ?l dl:concept <%sconcept/C0520679> ; dl:page ?p ; dl:mentionCount ?count .
          ?p dl:pageNumber ?number ; dl:inGuideline ?g . ?g ex:guidelineId ?guideline } ORDER BY DESC(?count) LIMIT 5''' % RESOURCE,
    'MeSH code of obstructive sleep apnea, English and German name': '''
        SELECT ?code ?name ?german WHERE {
          <%sconcept/C0520679> dl:hasCode ?c . ?c dl:terminology "mesh" ; dl:code ?code ; rdfs:label ?name .
          FILTER(LANG(?name) = "") OPTIONAL { ?c rdfs:label ?german FILTER(LANG(?german) = "de") } }''' % RESOURCE,
    'German facts that mention heart failure': '''
        SELECT ?text WHERE {
          ?c ex:containsCondition <%scondition/C0018801> ; ex:containsRecommendation ?f .
          ?f dl:language "de" ; ex:recommendationText ?text }''' % RESOURCE,
    'Drugs and therapies that treat heart failure (level4)': '''
        SELECT ?name (COUNT(?t) AS ?facts) WHERE {
          ?t ex:treatsCondition <%scondition/C0018801> ; ex:treatsDrug|ex:treatsTherapy ?x . ?x ex:agentName|ex:therapyName ?name }
        GROUP BY ?name ORDER BY DESC(?facts) LIMIT 10''' % RESOURCE,
    'Recommendations against a drug, with the drug (level4)': '''
        SELECT ?words ?force ?text WHERE {
          ?a dl:direction "AGAINST" ; dl:deonticForce ?force ; dl:hasTarget ?e ; dl:inFact ?f .
          ?e dl:surfaceForm ?words ; dl:headConcept ?c . ?d ex:hasAnnotation ?c ; a ex:Drug . ?f ex:recommendationText ?text }''',
}


def check(layer_files, counts):
    """Stage D: read every layer back with rdflib, count it, look for empty values, check that fact texts, page texts, concept
    names and mention words come back exactly as in the tables, read a sample of the N-Quads file, and ask some questions."""
    from rdflib import Dataset, Graph, Literal, Namespace, RDF
    ex, dl = Namespace(ONTOLOGY), Namespace(TERMS)

    def changed(graph, table, key, column, kind, prop):
        want = {f'{RESOURCE}{kind}/{r[key]}': unprotect(r[column]) for r in read(table, TABLES) if r[column]}
        got = {str(s): str(o) for s, o in graph.subject_objects(prop)}
        return sum(1 for s, value in want.items() if got.get(s) != value)

    report = {'statements_by_graph': counts, 'statements': sum(counts.values()), 'changed': {}}
    mentions = Graph()
    mentions.parse(layer_files['mentions'], format='nt')
    report['changed']['mention words'] = changed(mentions, 'mentions.csv', 'mention_id', 'surface', 'mention', dl.surfaceForm)
    report['link_sets_by_status'] = dict(collections.Counter(str(o) for o in mentions.objects(None, dl.linkStatus)))
    report['candidate_edges'] = sum(1 for _ in mentions.triples((None, dl.candidateConcept, None)))
    report['mention_empty_values'] = sum(1 for o in mentions.objects() if isinstance(o, Literal) and not str(o).strip())
    del mentions
    graph = Graph()
    for layer in layer_files:
        if layer != 'mentions':
            graph.parse(layer_files[layer], format='nt')
    report['by_class'] = {str(c).rsplit('/', 1)[-1]: sum(1 for _ in graph.subjects(RDF.type, c)) for c in sorted(set(graph.objects(None, RDF.type)))}
    report['empty_values'] = sum(1 for o in graph.objects() if isinstance(o, Literal) and not str(o).strip())
    report['changed'].update({
        'fact texts': changed(graph, 'facts.csv', 'fact_id', 'text', 'fact', ex.recommendationText),
        'concept names': changed(graph, 'concepts.csv', 'cui', 'name', 'concept', ex.conceptName),
        'page texts': changed(graph, 'pages.csv', 'page_id', 'text', 'page', dl.pageText)})
    report['facts_by_language'] = dict(collections.Counter(str(o) for s, o in graph.subject_objects(dl.language) if '/fact/' in str(s)))
    report['codes_by_terminology'] = dict(collections.Counter(str(o) for s, o in graph.subject_objects(dl.terminology)))
    report['page_concept_mentions'] = sum(int(o) for o in graph.objects(None, dl.mentionCount))
    sample = Dataset()
    with (OUT / 'guideline_kg.nq').open(encoding='utf-8') as f:
        lines = [line for n, line in enumerate(f) if n % 1000 == 0]
    sample.parse(data=''.join(lines), format='nquads')
    quads = list(sample.quads((None, None, None, None)))
    report['nquads_sample'] = {'lines': len(lines), 'statements_read': len(quads), 'named_graphs': len({str(c) for *_, c in quads})}
    prefixes = f'PREFIX ex: <{ONTOLOGY}> PREFIX dl: <{TERMS}> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> '
    report['questions'] = {}
    for question, sparql in QUESTIONS.items():
        rows = list(graph.query(prefixes + sparql))
        report['questions'][question] = {'answers': len(rows), 'first': [[str(v) if v is not None else '' for v in row] for row in rows[:3]]}
    return report


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    start = time.time()
    for old in ('guideline_kg.nt', 'rdfizer_config.ini', 'rdfizer.log'):  # the single-file output of 2026-11-09, replaced by the layers
        (OUT / old).unlink(missing_ok=True)
    report = {'prepared': prepare()}
    print(json.dumps(report['prepared'], indent=1), flush=True)
    layer_files = {}
    for layer in LAYERS + (('level4',) if report['prepared']['level4'] else ()):
        layer_files[layer] = run_rdfizer(layer)
        print(f'{layer}: SDM-RDFizer done at {time.time() - start:.0f} s', flush=True)
    counts = merge(layer_files)
    print('statements by named graph:', counts, flush=True)
    report['graph'] = check(layer_files, counts)
    report['seconds'] = round(time.time() - start)
    (OUT / 'report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report['graph'], indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
