"""The guideline knowledge graph of 29-30 Nov 2026: Diya's EER -> the ontology (GALLM/kg-build/ontology/digilearn.ttl) ->
one RML file (mapping/guideline-kg.rml.ttl, changes 1-13) -> these tables -> SDM-RDFizer once -> data/page-facts/knowledge_graph.
Run from the archive root: ../kg-tools-venv/Scripts/python.exe GALLM/build_knowledge_graph.py
What changed from the 17 Nov build (build_kg_v2.py, each tied to a change in the RML file): claims carry their treatment, the optional parts their own tables (no claim_parts.csv);
phrases carry their type (no level4_entity_types.csv); no Caution/Monitoring table; 5 role tables (no
level4_assertion_roles.csv); patient groups carry sex, age group and pregnancy as values (no group_characteristics.csv);
13 UMLS link tables (no umls_relations.csv), only between concepts in the graph, with the MED-RT drug -> drug-class links
in broader and the broader loops removed; no Outcome kind; codes only for concepts in the graph; no page number, class or
level node tables; a level of evidence only on a recommendation. SDM-RDFizer writes each triple's named graph (rr:graph);
the output is split by it into the layer files, so stages C-E work as in v2.

The 17 Nov build (approved 2026-11-12): ontology/digilearn.ttl v2 and the RML mappings in
kg_mappings_v2. It reads the same inputs as build_kg.py (the linked facts, the pages, Steffan's table units, the Level-4 readings)
plus UMLS on this laptop (names, semantic types, definitions, relations) and the SNOMED CT links fetched by fetch_snomed.py, and
writes one N-Quads file in which every statement sits in the named graph of its layer:
  statements  guidelines, statements (Recommendation or Explanation) with words, section, page number and grade nodes, and the
              concepts each statement names (dl:mentionsConcept, once per concept)
  concepts    one node per UMLS concept (2026-11-17; until then a second node per kind) with its name, types, definition, UMLS and
              SNOMED CT relations and codes, and its kinds as types (Disease, Symptom, Medication, Device, Procedure,
              LifestyleIntervention, EducationAndCounselling, CareAndFollowUp, LaboratoryTest, DiagnosticProcedure, Measurement,
              Score, SeverityStage, BodyStructure, Food, Behaviour, Outcome)
  pages       the 2,780 pages, the page of each statement, page-concept counts
  mentions    how the linker matched words to UMLS
  readings    what the model read: marked phrases, recommendation readings (Caution, Monitoring), relation readings, the run
  claims      treats, prevents, side-effect, interaction and outcome claims, doses, patient groups (age group, sex, pregnancy
              status, defining conditions) and care providers
  abbreviations  the full form of each abbreviation (ADHF: acute decompensated heart failure) on the phrases the model
              marked, from the guidelines' own definitions
  labels      an rdfs:label for every node that had only a code (2026-11-17): "Angiotensin receptor antagonist can cause
              Pulmonary hypoplasia", a statement's first words, "Dapagliflozin (medication)", "<guideline> p. 52"
  ontology    ontology/digilearn.ttl v2, so one import brings every class's meaning
Steffan's own graph of his 539 table units (the layer legacy-source until 2026-11-16) is left out: it repeated what our layers
hold, with each link stored both ways. Our statements keep his sentences, each linked to his text unit by dl:fromTextUnit.
 A prepare: the tables the mappings read (data/page-facts/knowledge_graph/tables); every class and property a table names is checked
            against the ontology, so a typo stops the build
 B run:     SDM-RDFizer once on the RML file, split by named graph into knowledge_graph/layers/<layer>.nt
 C merge:   all layers into knowledge_graph/guideline_kg.nq, every IRI checked (build_kg.bad_iri)
 D check:   counts per class and named graph, statements read back word for word, and a few questions the graph must answer
 E shapes:  the SHACL shapes of shapes/digilearn-shapes.ttl over the whole graph (2026-11-17); report.json says which rule broke
The graph holds UMLS and SNOMED CT names, so it stays on this laptop (GALLM is not in Git).
Run with the separate tool environment, from the thesis repo root:
  ../kg-tools-venv/Scripts/python.exe GALLM/build_knowledge_graph.py"""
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
    from .build_kg import (CONFIG, FACTS, GRAPH, LEVEL4, LINKS, META, SCORE, SOURCE, as_quad, bad_iri, is_recommendation,
                           level4_tables, mention_rows, protect, restore_quotes, semantic_types, unit_files, unprotect)
    from .rubbish import left_out, paper_titles
except ImportError:  # run as a script
    from build_kg import (CONFIG, FACTS, GRAPH, LEVEL4, LINKS, META, SCORE, SOURCE, as_quad, bad_iri, is_recommendation,
                          level4_tables, mention_rows, protect, restore_quotes, semantic_types, unit_files, unprotect)
    from rubbish import left_out, paper_titles

# 30 Nov: Steffan's per-unit files are in the thesis repo (gallm), not in this archive. build_kg reads them through a path
# relative to the folder the build runs from, so on 29 Nov, run from the archive, it found none and went on without them.
# Point build_kg at the thesis repo's copy (read only), and stop if it is not there.
UNIT_FOLDER = Path(__file__).resolve().parents[2] / 'gallm' / 'GuideLineKG' / '03-json-knowledge-graph' / 'output_json' / 'per_unit'
unit_files.__globals__['UNITS'] = UNIT_FOLDER
if not any(UNIT_FOLDER.glob('*.nt')):
    raise SystemExit(f"Steffan's per-unit files are missing: no .nt file in {UNIT_FOLDER}")

OUT = FACTS / 'knowledge_graph'
MHH = Path(__file__).resolve().parents[2] / 'mhh-data'  # pages.jsonl paths start here (3_page_transcriptions/...)
TABLES = OUT / 'tables'
LAYER_FILES = OUT / 'layers'
MAPPINGS = Path(__file__).with_name('mapping')
MAPPING_FILE = MAPPINGS / 'guideline-kg.rml.ttl'  # one file, sections 1-8
ONTOLOGY = Path(__file__).resolve().parents[2] / 'gallm' / 'GALLM' / 'kg-build' / 'ontology' / 'digilearn.ttl'  # the ontology of 29 Nov
LAYERS = ('statements', 'concepts', 'pages', 'mentions', 'readings', 'claims', 'abbreviations', 'labels')
TERMS = 'http://digistructmed.org/digilearn/terms/'
RESOURCE = 'http://digistructmed.org/digilearn/resource/'
# abbreviations and their full forms (2026-11-16): an abbreviation is 2-10 letters, digits, - or / with at least two capitals
ABBREVIATION = re.compile(r'^[A-Z][A-Za-z0-9\-/]{1,9}$')
DEFINED = re.compile(r'\(([A-Z][A-Za-z0-9\-/]{1,9})\)')  # "acute decompensated heart failure (ADHF)"
CLAUSE_END = re.compile(r'.*(?:[;:()\[\]]|[.,]\s)')  # a long form does not reach back past these
ACRONYMS = FACTS / 'hf_acronyms_steffan_branch.json'  # a short list of heart-failure acronyms, used when no sentence defines one

# our linker's kind of a concept -> (path in its ID, class); a procedure is split by UMLS semantic type below
KIND_CLASS = {'drug': ('medication', 'Medication'), 'device': ('device', 'Device'), 'anatomy': ('body-structure', 'BodyStructure'),
              'stage': ('stage', 'SeverityStage'), 'lifestyle': ('lifestyle', 'LifestyleIntervention'),
              'education': ('education', 'EducationAndCounselling'), 'care': ('care', 'CareAndFollowUp'), 'food': ('food', 'Food'),
              'behaviour': ('behaviour', 'Behaviour'), 'measure': ('measurement', 'Measurement'),
              'outcome': ('outcome', 'Outcome')}  # mortality, death, survival, quality of life (link_concepts.OUTCOME_CONCEPTS)
DISEASE_TYPES = {'T019', 'T020', 'T037', 'T046', 'T047', 'T048', 'T049', 'T050', 'T190', 'T191'}
SYMPTOM_TYPES = {'T184', 'T033'}
TREATMENT_PATHS = ('medication', 'device', 'procedure', 'lifestyle', 'education', 'care')  # in this order when a concept is several
# UMLS relations (MRREL reads "CUI2 RELA CUI1": heart failure may_be_treated_by dapagliflozin is CUI1=dapagliflozin) -> our property
UMLS_RELATIONS = {'isa': 'broader', 'may_treat': 'mayTreat', 'contraindicated_with_disease': 'contraindicatedIn',
                  'has_therapeutic_class': 'hasTherapeuticClass', 'disease_has_primary_anatomic_site': 'findingSite',
                  'disease_has_associated_anatomic_site': 'findingSite', 'has_manifestation': 'hasManifestation', 'has_form': 'hasForm',
                  'has_ingredient': 'hasIngredient', 'has_tradename': 'hasTradename'}
UMLS_PROPERTIES = ('broader', 'mayTreat', 'contraindicatedIn', 'causeOf', 'causativeAgentOf', 'findingSite', 'hasManifestation',
                   'hasTherapeuticClass', 'hasDisposition', 'hasForm', 'hasIngredient', 'hasActiveIngredient', 'hasTradename')
ROLE_TABLES = {'hasTarget': 'level4_reading_targets.csv', 'hasPopulation': 'level4_reading_populations.csv',
               'hasCondition': 'level4_reading_conditions.csv', 'hasOutcome': 'level4_reading_outcomes.csv',
               'hasException': 'level4_reading_exceptions.csv'}
# a claim's treatment is a column of claims.csv (every claim has one); its optional parts have their own tables, as
# SDM-RDFizer fills an empty cell in a template with "nan" (30 Nov: 11,606 links to concept/nan when they were columns)
CLAIM_PART_TABLES = {'conditionConcept': 'claim_conditions.csv', 'outcomeConcept': 'claim_outcomes.csv',
                     'secondMedication': 'claim_second_medications.csv'}
GROUP_COLUMNS = {'hasSex': 'sex', 'hasAgeGroup': 'age_group', 'hasPregnancyStatus': 'pregnancy'}
BROADER_SOURCES = {'MSH', 'NCI', 'MONDO', 'HPO', 'RXNORM'}  # is-a from these; others are too fine-grained or too many
DEFINITION_ORDER = ['MEDLINEPLUS', 'MSH', 'NCI', 'HPO', 'CSP', 'CHV', 'MSHGER']  # plain words first
CLASS_LABELS = {'I': 'Class I: is recommended', 'IIa': 'Class IIa: should be considered', 'IIb': 'Class IIb: may be considered',
                'III': 'Class III: is not recommended or harmful'}
CLAIM_OF_RELATION = {'TREATS': ('treats', 'TreatmentClaim'), 'PREVENTS': ('prevents', 'PreventionClaim'),
                     'CAUSES_ADVERSE_EVENT': ('side-effect', 'SideEffectClaim'), 'INTERACTS_WITH': ('interaction', 'InteractionClaim'),
                     'HAS_OUTCOME': ('outcome-claim', 'OutcomeClaim')}
AGE = [('older-adult', r'\belderly\b|\bolder\b|\bgeriatric|\baged?\s*(?:>|≥|over|above|of)?\s*(?:65|70|75|80)\b'),
       ('child', r'\bchild|\bpa?ediatric|\binfant|\bneonat'), ('adolescent', r'\badolescen|\bteen|\byoung adults?\b'),
       ('adult', r'\badults?\b')]
SEX = [('female', r'\bwom[ae]n\b|\bfemales?\b|\bmothers?\b|\bpregnan|\bpostpartum|\bperipartum|\bbreast-?feed|\blactat'),
       ('male', r'\bmen\b|\bmales?\b')]
PREGNANCY = [('planning-pregnancy', r'\bplanning (?:a )?pregnan|\bwish(?:ing)? to (?:become )?pregnan|\bchildbearing'),
             ('postpartum', r'\b(?:post|peri)partum\b|\bafter delivery'), ('breastfeeding', r'\bbreast-?feed|\blactat'),
             ('pregnant', r'\bpregnan')]
NOT_GROUPS = {'you', 'your', 'patienten'}  # "you" in a leaflet is the reader, not a group
# words that only point at people, not a group (2026-11-17: "patients" alone was the group of 606 recommendations)
POINTER_GROUP = re.compile(r'^(?:(?:such|these|this|those|that|the|all|some|other|any|most|many|every)(?: an?)? )?'
                           r'(?:patients?|people|persons?|individuals?|cases?|subjects?)$', re.I)
NOT_PROVIDERS = {'you', 'patient', 'patients', 'patienten', 'patientinnen', 'the patient', 'your', 'manufacturers', 'manufacturer'}
# dl:advice, what a reading tells you to do with its target. The model's direction alone is not enough: with DISCONTINUE it
# writes "avoid X" as FOR or as AGAINST, and "do not stop X" as AGAINST too; "avoidance of X is recommended" it reads as FOR X.
KEEP = re.compile(r'\b(?:not|never)\s+(?:be\s+)?(?:stop|discontinu|withdr[ae]w|interrupt|ceas)'
                  r'|\bnot (?:be )?recommended to (?:stop|discontinu|withdraw)', re.I)
AVOID_BEFORE = re.compile(r'\b(?:avoid(?:ing|ance of)?|refrain(?:ing)? from|advised? against|abstain(?:ing)? from|abstinence from)\b',
                          re.I)  # stop/quit/discontinue words are not used here: "after discontinuation of a VKA, X is recommended"
AVOID_AFTER = re.compile(r'^\s*(?:\([^)]*\)\s*)?(?:should|must|shall|can|may|need to|ought to)?\s*(?:generally\s+|strictly\s+|best\s+|also\s+)?'
                         r'(?:be|is|are)\s+(?:generally\s+|strictly\s+|best\s+)?(?:avoided|stopped|discontinued|withdrawn|ceased)\b', re.I)
AVOID_ITSELF = re.compile(r'\b(?:avoid|refrain|abstain|abstinence|stop|quit|cessation|discontinu|withdraw)', re.I)
NEW_ACTION = re.compile(r'\b(?:consider|recommend|use|used|using|start|give|take|prescribe|continu|switch|replace|add|offer|promote'
                        r'|limit|restart|resume|talk|find)', re.I)
NEGATION = re.compile(r"\bnot\b|n't\b|\bno need\b", re.I)
# words that make a "treats" reading a "prevents" one when they come before the condition (treats_or_not)
RISK_WORDS = re.compile(r'\b(?:reduc\w*|lower\w*|decreas\w*)\s+(?:the\s+)?(?:risk|incidence|occurrence|rate)s?\s+of\b'
                        r'|\bprevent\w*\b|\bprophyla\w*', re.I)
RISK_REACH = 60  # rule 3 (2026-11-17): the risk words end at most this many characters before the condition, in the same sentence
SENTENCE_BREAK = re.compile(r'[.;]\s')
# what an outcome can be (2026-11-17): a condition, finding or measure, or a hospital stay; never a body part, medicine, device,
# food or group of people ("cardiac mortality" had made Heart an outcome and "CV death" Cardiovascular: 106 such concepts)
OUTCOME_PATHS = {'condition', 'measurement', 'score', 'stage', 'outcome'}
HOSPITAL_STAY = re.compile(r'hospital|admission|readmission|discharge', re.I)
# statements that hold an old and a new guideline version, sentences with two grades, and the same sentence read twice (tidy())
VERSION_YEAR = re.compile(r'(?:^|;\s*)((?:19|20)\d\d):\s*')
VERSION_NAMED = re.compile(r'Recommendations? in ((?:19|20)\d\d) version:\s*', re.I)
GRADE_WORDS = [('III', r'\bnot (?:be )?(?:recommended|indicated)\b|\bshould not be\b|\b(?:is|are) (?:potentially )?harmful\b|\bno benefit\b'),
               ('IIb', r'\bmay (?:be )?(?:considered|reasonable)\b|\bmight be considered\b'),
               ('IIa', r'\bshould be considered\b|\b(?:is|are) reasonable\b|\bcan be (?:useful|beneficial)\b'),
               ('I', r'\b(?:is|are) (?:recommended|indicated)\b|\bshould be performed\b')]
CLASS_WITH_LEVEL = re.compile(r'^(.+?)\s*\(([ABC](?:-[A-Z]+)?)\)$')  # "I (B)": a class with its level in brackets
COPY_ORDER = {'table row': 0, 'prose': 1, 'table unit': 2}  # which of two copies stays: one with a page, then this order
ROLES = ('target', 'population', 'condition', 'outcome', 'exception')  # the phrase roles of a model reading


def read(name, folder=LINKS):
    if not (folder / name).exists():
        return []
    with (folder / name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def grade_class(value):
    """A class of recommendation as one of I, IIa, IIb, III ("2a", "III: Harm", "Class IIa", "(class IIb)", "COR I" and
    "IIa icon" included), or None."""
    v = re.sub(r'^\(?\s*(?:class|cor)\b\s*|\s*\)$|\s+icon$', '', value.strip(), flags=re.I)
    v = v.replace(' ', '').lower()
    if v.startswith('iii') or v in ('3',) or v.startswith('3:'):
        return 'III'
    return {'iia': 'IIa', '2a': 'IIa', 'iib': 'IIb', '2b': 'IIb', 'i': 'I', '1': 'I'}.get(v)


def grade_level(value):
    """A level of evidence as written (A, B, C, B-R, B-NR, C-LD, C-EO; "LOE B-R" and "B-NR^SR", supported by a systematic
    review, included), or None."""
    v = re.sub(r'[‐-―]', '-', value.strip().upper().replace(' ', ''))
    v = re.sub(r'^LOE:?|\^?SR$', '', v)
    return v if re.fullmatch(r'[ABC](?:-(?:R|NR|LD|EO))?', v) else None


def levels_in(value):
    """The levels of evidence written in one field: "B-NR;C-LD", "LOE A", "B-R B-NR" (several with a space). A part with any
    other word ("B Apolipoprotein B", "Major") gives none."""
    out = []
    for part in value.split(';'):
        if grade_level(part):
            out.append(grade_level(part))
        elif part.split() and all(grade_level(w) for w in part.split()):
            out += [grade_level(w) for w in part.split()]
    return out


def concept_classes(kinds, types, name):
    """Our ontology's (path, class) nodes for one linked concept, from the linker's kinds and the UMLS semantic types. A concept
    the linker saw as two kinds (a device that is also a drug) gets both; population and provider concepts get none (they are
    UMLS concepts the statements mention, and patient groups and providers are made from the model's phrases)."""
    nodes = set()
    for kind in kinds:
        if kind == 'disorder':
            nodes.add(('condition', 'Symptom' if types & SYMPTOM_TYPES and not types & DISEASE_TYPES else 'Disease'))
        elif kind == 'procedure':
            if 'T061' in types:
                nodes.add(('procedure', 'Procedure'))
            if 'T059' in types:
                nodes.add(('laboratory-test', 'LaboratoryTest'))
            if 'T060' in types:
                nodes.add(('diagnostic-procedure', 'DiagnosticProcedure'))
        elif kind in KIND_CLASS:
            path, cls = KIND_CLASS[kind]
            if kind in ('stage', 'measure') and SCORE.search(name):
                path, cls = 'score', 'Score'  # a rating scale is not a severity stage
            nodes.add((path, cls))
    return nodes


def slug(words):
    return re.sub(r'[^a-z0-9]+', '-', words.lower()).strip('-')[:80]


def characteristics(words):
    """(property, value kind, value) of a patient group, from its words: "pregnant women" -> female, pregnant."""
    found = []
    for prop, kind, rules in (('hasAgeGroup', 'age-group', AGE), ('hasSex', 'sex', SEX), ('hasPregnancyStatus', 'pregnancy-status', PREGNANCY)):
        for value, pattern in rules:
            if re.search(pattern, words, re.I):
                found.append((prop, kind, value))
                break  # the first rule wins: "older adults" is older, not adult
    return found


def avoided(text, start, end):
    """True when the statement's own words say to avoid the words at text[start:end]: "avoidance of X", "avoid X", "X should
    be avoided" or "X should be stopped". The avoid word must be close (at most 80 characters, no new action such as "consider"
    between) and not negated ("does not suggest to avoid X"); "To avoid hypotension, X ..." is a purpose, not an avoiding of X."""
    before = re.split(r'[.;:]', text[:start])[-1]
    found = list(AVOID_BEFORE.finditer(before))
    if found:
        m = found[-1]
        between = before[m.end():]
        purpose = m.group().lower().startswith('avoid') and before[:m.start()].lower().endswith('to ') and ',' in between
        modifier = re.match(r'\s*(?:drug\s+)?interactions?\b', text[end:], re.I)  # "avoiding statin interactions"
        if len(between) <= 80 and not purpose and not modifier and not NEW_ACTION.search(between) \
                and not NEGATION.search(before[:m.start()]):
            return True
    return bool(AVOID_AFTER.search(text[end:]))


def advice(direction, operation, status, trigger, text, targets):
    """What a reading tells you to do with its targets (spans of text): 'do', 'avoid' (avoid or stop it) or 'keep' (do not stop
    it); '' when the reading makes no recommendation. A target that is itself the avoiding ("avoiding smoking") is done."""
    if status != 'PRESENT' or direction not in ('FOR', 'AGAINST'):
        return ''
    if KEEP.search(trigger or text) or (operation == 'CONTINUE' and direction == 'FOR'):
        return 'keep'
    if direction == 'AGAINST' or operation == 'DISCONTINUE':
        return 'avoid'
    plain = [(s, e) for s, e in targets if not AVOID_ITSELF.search(text[s:e].strip())]
    if plain and all(avoided(text, s, e) for s, e in plain):
        return 'avoid'
    return 'do'


def treats_or_not(text, medicine, condition, grades, avoid_spans):
    """What a model reading "medicine TREATS condition" becomes (rules approved 2026-11-16, tried on graph v2's 3,562 treats
    links): 'not recommended' when the statement is Class III (rule 1, e.g. "SSRIs are not recommended" read as SSRIs treat
    depression); 'avoided' when the model's own recommendation reading of the statement says to avoid or stop that medicine
    (rule 2, avoid_spans, e.g. "Beta-blocker; ... Renal impairment: stop" read as beta-blockers treat renal insufficiency);
    both are no claim. 'prevents' when risk words come shortly before the condition in the same sentence (rule 3, e.g.
    "statins reduce the risk of SCD"; until 2026-11-17 any risk word earlier in the text counted, so "isoproterenol may prevent
    arrhythmia. Beta-blockers are indicated in polymorphic VT" made beta-blockers prevent VT, 51 of 204 such links);
    else 'treats'. medicine and condition are (start, end) spans in text."""
    if 'III' in grades:
        return 'not recommended'
    if any(s < medicine[1] and medicine[0] < e for s, e in avoid_spans):
        return 'avoided'
    risks = [m for m in RISK_WORDS.finditer(text) if m.end() <= condition[0]]
    if risks:
        gap = text[risks[-1].end():condition[0]]
        if len(gap) <= RISK_REACH and not SENTENCE_BREAK.search(gap):
            return 'prevents'
    return 'treats'


def outcome_concept(phrase, mentions, paths_of, name_of):
    """The concept an outcome phrase is about: the last concept named inside it that can be an outcome (OUTCOME_PATHS, or a
    hospital stay), as an English phrase ends in its head ("HF hospitalization" -> hospitalization). None when there is none
    ("cardiac mortality": its only concept is the heart). phrase and mentions have start and end; mentions have a cui."""
    def can_be(cui):
        paths = paths_of(cui)
        return bool(paths & OUTCOME_PATHS) or ('care' in paths and bool(HOSPITAL_STAY.search(name_of(cui))))
    inside = [m for m in mentions if int(m['start']) >= int(phrase['start']) and int(m['end']) <= int(phrase['end']) and can_be(m['cui'])]
    return max(inside, key=lambda m: (int(m['end']), int(m['start'])))['cui'] if inside else None


# when the model gave the same words two types, the more specific one stays (2026-11-17, 67 phrases: "physical activity" as a
# condition and a procedure is a procedure, "lead complications" as a condition and an adverse event is an adverse event)
TYPE_ORDER = ['MEDICATION', 'DEVICE', 'PROCEDURE_OR_INTERVENTION', 'ADVERSE_EVENT', 'OUTCOME', 'TEST_OR_MEASUREMENT', 'CONDITION_OR_FINDING',
              'DOSE', 'FREQUENCY', 'VALUE', 'TIME', 'POPULATION', 'ACTOR', 'ANATOMY']


def tidy_readings(l4):
    """The model's readings before they become nodes: one type per phrase (TYPE_ORDER), and no relation from a phrase to itself
    (81 on 2026-11-17, e.g. a phrase ASSOCIATED_WITH itself). Changes l4 in place; returns counts."""
    counts = collections.Counter()
    types = collections.defaultdict(list)
    for row in l4['level4_entity_types.csv']:
        types[row['entity_id']].append(row['type'])
    rank = lambda t: TYPE_ORDER.index(t) if t in TYPE_ORDER else len(TYPE_ORDER)
    keep = {e: min(ts, key=rank) for e, ts in types.items()}
    counts['phrases with two types: the more specific kept'] = sum(1 for ts in types.values() if len(set(ts)) > 1)
    l4['level4_entity_types.csv'] = [{'entity_id': e, 'type': t} for e, t in keep.items()]
    relations = l4['level4_relations.csv']
    l4['level4_relations.csv'] = [r for r in relations if r['subject'] != r['object']]
    counts['relations from a phrase to itself left out'] = len(relations) - len(l4['level4_relations.csv'])
    return dict(counts)


CLAIM_VERBS = {'TreatmentClaim': 'treats', 'PreventionClaim': 'prevents', 'SideEffectClaim': 'can cause', 'OutcomeClaim': 'changes',
               'InteractionClaim': 'interacts with'}


def short(text, most=80):
    """Text on one line, cut at a word before `most` characters, with … when cut."""
    text = re.sub(r'\s+', ' ', text).strip()
    return text if len(text) <= most else text[:most].rsplit(' ', 1)[0].rstrip(' ,;:') + '…'


def labels_of(tables, name_of):
    """A readable label (rdfs:label, the labels layer, 2026-11-17) for every node that had only a code: statements, guidelines,
    pages, claims, readings, marked phrases, mentions and their link sets, doses, page-concept counts and the model run. Concepts,
    groups, providers and grades keep their dl:name. Rows: path (as in the node's IRI), id, label."""
    out = []
    add = lambda path, node, label: out.append({'path': path, 'id': node, 'label': short(label)}) if label and label.strip() else None
    title = {g['guideline_id']: g['title'] for g in tables['guidelines.csv']}
    for g in tables['guidelines.csv']:
        add('guideline', g['guideline_id'], g['title'])
    for f in tables['facts.csv']:
        add('fact', f['fact_id'], f['text'])
    page_label = {p['page_id']: f"{title.get(p['guideline_id'], p['guideline_id'])} p. {p['page']}" for p in tables['pages.csv']}
    for p in tables['pages.csv']:
        add('page', p['page_id'], page_label[p['page_id']])
    optional = collections.defaultdict(dict)  # the treatment is a column of the claim; the other parts have their own tables
    for prop, table in CLAIM_PART_TABLES.items():
        for r in tables[table]:
            optional[(r['path'], r['claim_id'])][prop] = r['cui']
    for c in tables['claims.csv']:
        part = {'treatmentConcept': c['treatment_cui'], **optional[(c['path'], c['claim_id'])]}
        other = next((part[k] for k in ('conditionConcept', 'outcomeConcept', 'secondMedication') if k in part), '')
        add(c['path'], c['claim_id'], f"{name_of(part.get('treatmentConcept', ''))} {CLAIM_VERBS.get(c['class'], 'and')} {name_of(other)}")
    words = {e['entity_id']: re.sub(r'\s+', ' ', e['text']).strip() for e in tables['level4_entities.csv']}
    for r in tables['level4_relations.csv']:
        verb = ('not ' if r['negated'] == 'true' else '') + r['predicate'].lower().replace('_', ' ')
        add('relation', r['relation_id'], f"{words.get(r['subject'], '?')} {verb} {words.get(r['object'], '?')}")
    targets = collections.defaultdict(list)
    for r in tables['level4_reading_targets.csv']:  # one table per role
        targets[r['assertion_id']].append(words.get(r['entity_id'], '?'))
    for a in tables['level4_assertions.csv']:
        what = {'avoid': 'avoid', 'keep': 'keep'}.get(a['advice']) or {'FOR': 'recommend', 'AGAINST': 'against'}.get(a['direction']) \
            or a['status'].lower().replace('_', ' ')
        add('assertion', a['assertion_id'], f"{what}: {', '.join(targets[a['assertion_id']])}" if targets[a['assertion_id']] else what)
    kind = {e['entity_id']: e['type'].lower().replace('_', ' ') for e in tables['level4_entities.csv'] if e.get('type')}
    for e in tables['level4_entities.csv']:
        add('entity', e['entity_id'], f"{words[e['entity_id']]} ({kind[e['entity_id']]})" if e['entity_id'] in kind else words[e['entity_id']])
    for m in tables['mentions.csv']:
        add('mention', m['mention_id'], m['surface'])
        add('linkset', m['mention_id'], f"concepts for \"{m['surface']}\"")
    for d in tables['doses.csv']:
        add('dose', d['dose_id'], d['text'])
    page_number = {p['page_id']: p['page'] for p in tables['pages.csv']}
    for p in tables['page_concepts.csv']:
        add('page-concept', p['link_id'], f"{name_of(p['cui'])} on p. {page_number.get(p['page_id'], '?')} ({p['count']}×)")
    for r in tables['level4_runs.csv']:
        add('annotation-run', r['run_id'], r['model'])
    return out


def is_abbreviation(text):
    """2-10 letters, digits, - or / with at least two capitals, and not a grade ("(IIa)" or "(B-NR)" after a sentence)."""
    return bool(ABBREVIATION.match(text)) and sum(c.isupper() for c in text) >= 2 and not grade_class(text) and not levels_in(text)


def long_form(short, before):
    """The full form a text gives an abbreviation just before "(short)", by Schwartz and Hearst (2003): the shortest run of the
    last words whose letters hold the abbreviation's letters and digits in order, its first letter starting a word, within
    min(n + 5, 2n) words and not past a clause end. None when there is no such run."""
    before = CLAUSE_END.sub('', before)
    text = ' '.join(before.split()[-min(len(short) + 5, len(short) * 2):])
    s, l = len(short) - 1, len(text) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while l >= 0 and (text[l].lower() != c or (s == 0 and l > 0 and text[l - 1].isalnum())):
            l -= 1
        if l < 0:
            return None
        l, s = l - 1, s - 1
    found = text[text.rfind(' ', 0, l + 1) + 1:]
    return found if len(found) > len(short) and found.lower() != short.lower() else None


def full_forms(facts, guideline_of, acronyms=()):
    """The full form of every abbreviation the statements define ("acute decompensated heart failure (ADHF)"): per guideline,
    and over all guidelines (the form most statements use), then the acronym list for abbreviations no statement defines.
    A capital only from the start of a sentence is lowered ("Electrical storm" -> "electrical storm")."""
    per, everywhere = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for f in facts:
        for m in DEFINED.finditer(f['text']):
            short = m.group(1)
            found = is_abbreviation(short) and long_form(short, f['text'][:m.start()])
            if found:
                words = found.split()
                if words[0][:1].isupper() and words[0][1:].islower() and all(w.islower() for w in words[1:]):
                    found = found[0].lower() + found[1:]
                per[(guideline_of.get(f['fact_id']), short)][found] += 1
                everywhere[short][found] += 1
    pick = lambda forms: max(forms.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
    per = {key: pick(forms) for key, forms in per.items()}
    everywhere = {short: pick(forms) for short, forms in everywhere.items()}
    for short, full in acronyms:
        everywhere.setdefault(short, full)
    return per, everywhere


def full_form_of(text, guideline, per, everywhere):
    """The full form of an abbreviation as written in a statement of this guideline: the guideline's own definition, else the
    common one; a plural ("ICDs") from its singular. '' when it is not an abbreviation or nobody defines it."""
    text = text.strip()
    if not is_abbreviation(text):
        return ''
    for short, plural in ((text, ''), (text[:-1], 's') if text.endswith('s') else (None, '')):
        if short and (found := per.get((guideline, short)) or everywhere.get(short)):
            return found + plural if not found.endswith(plural) else found
    return ''


def grades_of(fact):
    """The classes of recommendation of a statement, in the order they are written."""
    return [g for v in fact['class'].split(';') if (g := grade_class(v))]


def grade_from_words(text):
    """The class the standard guideline wording gives ("is recommended" I, "should be considered" IIa, "may be considered" IIb,
    "is not recommended" III), or None when the words give none or more than one."""
    found = {g for g, pattern in GRADE_WORDS if re.search(pattern, text, re.I)}
    return found.pop() if len(found) == 1 else None


def newest_version(text, grades):
    """(start, end, grade) of the newest version in a statement that holds an old and a new one ("2021: X; 2016: Y",
    "Recommendations in 2013 version: X; Recommendations in 2021 version: Y", "X; 2013: IIa; 2021: IIb"), or None. The grades
    are written in the order of the versions; when their number does not fit, the newest version's own words decide."""
    for pattern in (VERSION_YEAR, VERSION_NAMED):
        marks = list(pattern.finditer(text))
        if len(marks) < 2:
            continue
        parts = []
        for i, m in enumerate(marks):
            s, e = m.end(), marks[i + 1].start() if i + 1 < len(marks) else len(text)
            while e > s and text[e - 1] in ' ;':
                e -= 1
            parts.append((int(m.group(1)), s, e))
        year, s, e = max(parts)
        if all(grade_class(text[a:b].strip(' .')) for _, a, b in parts):  # the versions are only grades: "X; 2013: IIa; 2021: IIb"
            return 0, marks[0].start(), grade_class(text[s:e].strip(' .'))
        if not grades:  # a table of yearly figures ("2019: 166; 2020: 144"), not guideline versions
            return None
        grade = grades[parts.index((year, s, e))] if len(grades) == len(parts) else grade_from_words(text[s:e])
        return s, e, grade
    return None


def core_words(text):
    """The words of a statement without "Recommendations:", numbering and citation numbers, to find the same sentence twice."""
    t = re.sub(r'^(?:recommendations?|new or revised|components|note)\s*:\s*', '', text.strip(), flags=re.I)
    t = re.sub(r'^\s*(?:\d+(?:\.\d+)*[.)]|[•\-–])\s*', '', t)
    t = re.sub(r'(?<=[a-z.)])[\d,–\-]+(?=\s*$)', '', t)
    t = re.sub(r'\([S\d.,–\- ]{1,120}\)', '', t)
    return re.sub(r'\W+', ' ', t).strip().lower()


def tidy(facts, guideline, read=frozenset()):
    """The statements before the tables are made. (1) A statement with an old and a new guideline version keeps only the
    newest version's words and grade. (2) A sentence with two grades keeps the one its own wording gives, else the one of its
    other copy. (3) The same sentence of the same guideline read twice (the PDF's table, the PDF's text, Steffan's table
    unit) keeps one statement (2026-11-16, near copies were linked with owl:sameAs before): the one the model read (`read`,
    fact ids), then one with a page, then a PDF table row. An exact copy gives it its grade, level, section and page; a copy
    with small differences ("Recommendations:", numbering, citation numbers) gives it its section and page, and its grade and
    level only when all such copies agree. The pages and table unit of every removed copy go to it as well (build()). As the
    statement that stays is the one the model read, a copy's reading is never needed, so no reading moves to other words.
    Returns the facts that stay (new dicts), {fact: (start, end)} of cut statements, {removed: stays} and counts."""
    out, cut, counts, unresolved = [], {}, collections.Counter(), []
    for f in facts:
        f = dict(f)
        if not levels_in(f['level']):  # a table whose class column holds the level ("C", "I (B)"): the level moves to its column
            with_level = CLASS_WITH_LEVEL.match(f['class'].strip())
            if levels_in(f['class']):
                f['class'], f['level'] = '', ';'.join(levels_in(f['class']))
                counts['level moved out of the class column'] += 1
            elif with_level and grade_class(with_level[1]) and grade_level(with_level[2]):
                f['class'], f['level'] = with_level[1], with_level[2]
                counts['level moved out of the class column'] += 1
        grades = grades_of(f)
        version = newest_version(f['text'], grades)
        if version:
            s, e, grade = version
            cut[f['fact_id']] = (s, e)
            f['text'], f['class'] = f['text'][s:e], grade or ''
            counts['old and new version: newest kept'] += 1
        elif len(set(grades)) > 1:
            grade = grade_from_words(f['text'])
            if grade in grades:
                f['class'] = grade
                counts['two grades: the wording decides'] += 1
            else:
                unresolved.append(f)
        out.append(f)
    groups = collections.defaultdict(list)
    for f in out:
        if len(core_words(f['text'])) >= 25:
            groups[(guideline[f['fact_id']], core_words(f['text']))].append(f)
    removed = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda f: (f['fact_id'] not in read, not f['page'], COPY_ORDER.get(f['kind'], 3), f['fact_id']))
        single = {g for f in group if len(set(grades_of(f))) == 1 for g in grades_of(f)}
        for f in group:
            if f in unresolved and len(single) == 1:
                f['class'] = next(iter(single))
                unresolved.remove(f)
                counts['two grades: the other copy decides'] += 1
        stays = {}
        for f in group:
            words = re.sub(r'\s+', ' ', f['text']).strip()
            if words in stays:
                keep = stays[words]
                removed[f['fact_id']] = keep['fact_id']
                counts['exact copies removed'] += 1
                for field in ('class', 'level', 'section', 'page'):
                    keep[field] = keep[field] or f[field]
            else:
                stays[words] = f
        main = group[0]
        copies = [f for f in stays.values() if f is not main]
        # the main statement gets the grade and level its copies agree on when it has none
        for field, read_all in (('class', grades_of), ('level', lambda f: levels_in(f['level']))):
            if copies and not read_all(main):
                found = {g for f in copies for g in read_all(f)}
                if len(found) == 1:
                    main[field] = found.pop()
                    counts[f'{field} given to the main statement by its copy'] += 1
                elif found:
                    counts[f'{field}: near copies disagree, none given'] += 1
        for f in copies:  # near copies are removed too; their exact copies (removed above) now point to the main statement
            removed[f['fact_id']] = main['fact_id']
            counts['near copies removed'] += 1
            for field in ('section', 'page'):
                main[field] = main[field] or f[field]
    removed = {copy: removed.get(keep, keep) for copy, keep in removed.items()}
    counts['two grades left (kept both)'] = len([f for f in unresolved if f['fact_id'] not in removed])
    return [f for f in out if f['fact_id'] not in removed], cut, removed, dict(counts)


def cut_annotation(annotation, span):
    """The model's reading of a statement whose words were cut to text[start:end]: phrases outside are dropped, the rest moved."""
    if not span:
        return annotation
    s, e = span
    entities = [dict(x, start=x['start'] - s, end=x['end'] - s) for x in annotation['entities'] if x['start'] >= s and x['end'] <= e]
    ids = {x['id'] for x in entities}
    assertion = annotation['assertion']
    if assertion:
        assertion = {k: [i for i in v if i in ids] if k in ROLES else v for k, v in assertion.items()}
        if annotation['assertion'].get('target') and not assertion.get('target'):
            assertion = None  # the reading was about the old version
    relations = [r for r in annotation['relations'] if r['subject'] in ids and r['object'] in ids]
    return dict(annotation, entities=entities, assertion=assertion, relations=relations)


def umls_knowledge(linked):
    """Relations UMLS (on this laptop) gives between concepts, as (cui, property, related_cui), and definitions. Relations with both
    ends among the linked concepts, plus broader and therapeutic class to any concept (they name the classes our concepts are in)."""
    relations, related, medrt = set(), set(), set()
    with (META / 'MRREL.RRF').open(encoding='utf-8') as f:
        for line in f:
            p = line.split('|', 12)
            cui1, cui2, rela, sab = p[0], p[4], p[7], p[10]
            if sab == 'MED-RT' and rela == 'has_parent' and cui2 in linked and cui1 != cui2:
                medrt.add((cui2, cui1))  # CUI2 has_parent CUI1, a drug and its class; kept later if the class is [EPC]
            prop = UMLS_RELATIONS.get(rela)
            if not prop or cui1 == cui2 or cui2 not in linked:
                continue
            if prop == 'broader' and sab not in BROADER_SOURCES:
                continue
            if cui1 in linked or prop in ('broader', 'hasTherapeuticClass'):
                relations.add((cui2, prop, cui1))  # CUI2 RELA CUI1
                related.add(cui1)
    definitions = {}
    with (META / 'MRDEF.RRF').open(encoding='utf-8') as f:
        for line in f:
            p = line.split('|')
            cui, sab, text = p[0], p[4], p[5]
            if cui in linked and sab in DEFINITION_ORDER:
                rank = DEFINITION_ORDER.index(sab)
                if cui not in definitions or rank < definitions[cui][0]:
                    definitions[cui] = (rank, sab, re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', text)).strip())
    return relations, related, {c: (s, t) for c, (_, s, t) in definitions.items() if t}, medrt


def epc_classes():
    """The MED-RT established pharmacologic classes (names ending in [EPC]), e.g. Sodium-Glucose Cotransporter 2
    Inhibitor [EPC]."""
    out = set()
    with (META / 'MRCONSO.RRF').open(encoding='utf-8') as f:
        for line in f:
            p = line.split('|', 15)
            if p[11] == 'MED-RT' and p[14].endswith('[EPC]'):
                out.add(p[0])
    return out


def english_names(cuis):
    """The English name of each concept: a current name before an obsolete one (a deprecated LOINC code such as C0364853 has only
    obsolete names, and until 2026-11-17 it got none), one without a colon (a LOINC name such as "Level of evidence:Find:Pt:
    Bld/Tiss:Nom" is a code, not a name), then UMLS's preferred one, then UMLS's own (MTH), else the first English name."""
    best = {}
    with (META / 'MRCONSO.RRF').open(encoding='utf-8') as f:
        for line in f:
            p = line.split('|')
            if p[0] in cuis and p[1] == 'ENG':
                rank = (p[16] != 'N', ':' in p[14], not (p[2] == 'P' and p[4] == 'PF' and p[6] == 'Y'), p[11] != 'MTH')
                if p[0] not in best or rank < best[p[0]][0]:
                    best[p[0]] = (rank, p[14])
    return {c: name for c, (_, name) in best.items()}


def type_names(cuis):
    out = collections.defaultdict(set)
    with (META / 'MRSTY.RRF').open(encoding='utf-8') as f:
        for line in f:
            p = line.split('|')
            if p[0] in cuis:
                out[p[0]].add(p[3])
    return out


def ontology_terms():
    """Every class and property ontology v2 declares, so a table can only name those."""
    text = ONTOLOGY.read_text(encoding='utf-8')
    return set(re.findall(r'^dl:(\w+) rdf:type owl:(?:Class|ObjectProperty|DatatypeProperty)', text, re.M))


def page_texts(pages, folder=MHH):
    """(document, page) -> the page's transcription, read when first asked. Stops when no page is on this laptop, because
    paper_titles would then find nothing without saying so."""
    paths = {(p['document'], str(p['page'])): folder / p['path'] for p in pages}
    if not any(path.exists() for path in paths.values()):
        raise SystemExit(f'No page transcriptions under {folder}: paper titles cannot be found.')
    cache = {}

    def text(document, page):
        key = (document, str(page))
        if key not in cache:
            path = paths.get(key)
            cache[key] = path.read_text(encoding='utf-8') if path and path.exists() else None
        return cache[key]
    return text


def prepare():
    """Stage A: the tables the RML file reads (mapping/guideline-kg.rml.ttl), with counts."""
    start = time.time()
    facts, links, concepts, codes = read('facts.csv'), read('fact_concepts.csv'), read('concepts.csv'), read('concept_codes.csv')
    pages = [json.loads(line) for line in (FACTS / 'pages.jsonl').read_text(encoding='utf-8').splitlines()]
    why_out = collections.Counter(filter(None, (left_out(f) for f in facts)))
    facts = [f for f in facts if not left_out(f)]
    titles = paper_titles(facts, page_texts(pages))
    why_out['paper title'] = len(titles)
    facts = [f for f in facts if f['fact_id'] not in titles]
    kept = {f['fact_id'] for f in facts}
    links = [x for x in links if x['fact_id'] in kept]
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
    annotations = [json.loads(line) for line in (LEVEL4 / 'annotations.jsonl').read_text(encoding='utf-8').splitlines()] \
        if (LEVEL4 / 'annotations.jsonl').exists() else []
    read_by_model = {a['fact_id'] for a in annotations}
    read_facts = facts
    facts, cut, removed, tidied = tidy(read_facts, guideline, read_by_model)
    kept = {f['fact_id'] for f in facts}
    links = [dict(x, start=str(int(x['start']) - cut[x['fact_id']][0]), end=str(int(x['end']) - cut[x['fact_id']][0]))
             if x['fact_id'] in cut else x for x in links if x['fact_id'] in kept and
             (x['fact_id'] not in cut or cut[x['fact_id']][0] <= int(x['start']) and int(x['end']) <= cut[x['fact_id']][1])]
    on_page, bridges = set(), set()
    for f in read_facts:  # a removed copy's pages and table unit go to the statement that stays
        fid = removed.get(f['fact_id'], f['fact_id'])
        if f['source'] == 'page':
            ids = [page_of.get((f['document'], int(f['page'])))]
        else:
            unit = units.get(f['document'], {})
            ids = unit.get('pages', [])
            if f['text'] in unit.get('text_units', {}):
                bridges.add((fid, unit['text_units'][f['text']]))
        on_page.update((fid, p) for p in ids if p in page_ids)
    on_page = [{'fact_id': f, 'page_id': p} for f, p in sorted(on_page)]
    bridges = [{'fact_id': f, 'text_unit': u} for f, u in sorted(bridges)]
    print(f'facts and pages read in {time.time() - start:.0f} s; tidied: {tidied}', flush=True)

    # concepts: kinds from the linker, classes from kinds and UMLS types
    names = {c['cui']: c['name'] for c in concepts}
    kinds = {c['cui']: set(filter(None, c['kinds'].split(';'))) for c in concepts}
    linked = sorted({x['cui'] for x in links})
    types = semantic_types(set(linked))
    nodes = {c: concept_classes(kinds.get(c, set()), types[c], names.get(c, '')) for c in linked}
    path_of = lambda cui, wanted: next((p for p in wanted for q, _ in nodes.get(cui, ()) if q == p), None)

    # the model's readings, its phrases' head concepts, and the claims made from its relations
    mentions, candidates = [], []
    for x in links:
        mention, ranked = mention_rows(x)
        mentions.append(mention)
        candidates += ranked
    classes_v1 = {c: {'condition'} if any(p == 'condition' for p, _ in nodes[c]) else
                  {'drug'} if any(p == 'medication' for p, _ in nodes[c]) else
                  {'therapy'} if any(p in TREATMENT_PATHS[1:] for p, _ in nodes[c]) else
                  {'assessment'} if any(p in ('laboratory-test', 'diagnostic-procedure', 'measurement', 'score') for p, _ in nodes[c]) else set()
                  for c in linked}  # what head_concept prefers for each phrase type
    annotations = [dict(a, fact_id=removed[a['fact_id']]) if a['fact_id'] in removed else a for a in annotations
                   if a['fact_id'] in kept or a['fact_id'] in removed and removed[a['fact_id']] not in read_by_model]
    annotations = [cut_annotation(a, cut.get(a['fact_id'])) for a in annotations]  # a removed copy's reading only if the other has none
    run = json.loads((LEVEL4 / 'run.json').read_text(encoding='utf-8'))
    run = {'run_id': 'level4', 'model': run['model'], 'reasoning': run['reasoning'], 'prompt_sha1': run['prompt_sha1'],
           'dates': ';'.join(run['dates'])}
    l4 = level4_tables(annotations, mentions, classes_v1, lambda c: names.get(c, ''), run)
    readings_tidied = tidy_readings(l4)
    entity_type = {r['entity_id']: r['type'] for r in l4['level4_entity_types.csv']}
    head = {r['entity_id']: r['cui'] for r in l4['level4_entity_concepts.csv']}
    entities = {r['entity_id']: r for r in l4['level4_entities.csv']}
    # what each reading tells you to do (dl:advice), and Caution from it: a reading to avoid or stop something
    text_of = {f['fact_id']: f['text'] for f in facts}
    targets_of = collections.defaultdict(list)
    for r in l4['level4_assertion_roles.csv']:
        if r['role'] == 'hasTarget':
            targets_of[r['assertion_id']].append((int(entities[r['entity_id']]['start']), int(entities[r['entity_id']]['end'])))
    for a in l4['level4_assertions.csv']:
        a['advice'] = advice(a['direction'], a['operation'], a['status'], a['trigger'], text_of.get(a['fact_id'], ''),
                             targets_of[a['assertion_id']])
    l4['level4_assertion_classes.csv'] = [r for r in l4['level4_assertion_classes.csv'] if r['class'] != 'Caution'] + \
        [{'assertion_id': a['assertion_id'], 'class': 'Caution'} for a in l4['level4_assertions.csv'] if a['advice'] == 'avoid']
    mentions_of = collections.defaultdict(list)
    for m in mentions:
        mentions_of[m['fact_id']].append(m)
    paths_of = lambda cui: {p for p, _ in nodes.get(cui, ())}
    outcome_of = lambda entity_id: outcome_concept(entities[entity_id], mentions_of[entities[entity_id]['fact_id']], paths_of,
                                                   lambda c: names.get(c, ''))
    outcome_phrases = [e for e, t in entity_type.items() if t == 'OUTCOME']
    outcome_cuis = {c for e in outcome_phrases if (c := outcome_of(e))}
    avoid_spans = collections.defaultdict(list)  # per statement: the targets a reading says to avoid or stop (treats_or_not)
    for a in l4['level4_assertions.csv']:
        if a['advice'] == 'avoid':
            avoid_spans[a['fact_id']] += targets_of[a['assertion_id']]
    grades = {f['fact_id']: grades_of(f) for f in facts}
    span = lambda entity_id: (int(entities[entity_id]['start']), int(entities[entity_id]['end']))
    link_rules = collections.Counter()
    claims, parts = [], []
    for r in l4['level4_relations.csv']:
        if r['negated'] == 'true' or r['predicate'] not in CLAIM_OF_RELATION:
            continue
        doer, target = head.get(r['subject']), head.get(r['object'])
        if not doer or not target:
            continue
        path, cls = CLAIM_OF_RELATION[r['predicate']]
        treatment = path_of(doer, ('medication',) if r['predicate'] == 'INTERACTS_WITH' else TREATMENT_PATHS)
        if not treatment:
            continue
        if r['predicate'] == 'INTERACTS_WITH':
            other = path_of(target, ('medication',))
            second = [('secondMedication', 'medication', target)] if other else []
        elif r['predicate'] == 'HAS_OUTCOME':  # the outcome is what the phrase is about, not its head word (outcome_concept)
            outcome = outcome_of(r['object'])
            if outcome:
                outcome_cuis.add(outcome)
            second = [('outcomeConcept', 'outcome', outcome)] if outcome else []
        else:
            second = [('conditionConcept', 'condition', target)] if path_of(target, ('condition',)) else []
        if not second:
            continue
        if any(cui == doer for _, _, cui in second):  # "antiarrhythmics interact with antiarrhythmic agents": one concept twice
            link_rules['claim left out: both ends the same concept'] += 1
            continue
        if r['predicate'] == 'TREATS':
            kind = treats_or_not(text_of.get(r['fact_id'], ''), span(r['subject']), span(r['object']), grades.get(r['fact_id'], []),
                                 avoid_spans[r['fact_id']])
            if kind in ('not recommended', 'avoided'):
                link_rules[f'treats link left out: {kind}'] += 1
                continue
            if kind == 'prevents':
                path, cls = CLAIM_OF_RELATION['PREVENTS']
                link_rules['treats link made prevents'] += 1
        claims.append({'path': path, 'claim_id': r['relation_id'], 'class': cls, 'fact_id': r['fact_id'], 'relation_id': r['relation_id']})
        parts += [{'path': path, 'claim_id': r['relation_id'], 'property': 'treatmentConcept', 'kind': treatment, 'cui': doer}] + \
                 [{'path': path, 'claim_id': r['relation_id'], 'property': p, 'kind': k, 'cui': c} for p, k, c in second]

    # doses: the medication named last before the dose in the same statement
    doses, medication_doses = [], []
    by_fact = collections.defaultdict(list)
    for e in entities.values():
        by_fact[e['fact_id']].append(e)
    for e in entities.values():
        if entity_type.get(e['entity_id']) != 'DOSE':
            continue
        doses.append({'dose_id': e['entity_id'], 'fact_id': e['fact_id'], 'text': e['text']})
        before = [m for m in by_fact[e['fact_id']] if entity_type.get(m['entity_id']) == 'MEDICATION' and int(m['end']) <= int(e['start'])
                  and path_of(head.get(m['entity_id'], ''), ('medication',))]
        if before:
            medication_doses.append({'cui': head[max(before, key=lambda m: int(m['end']))['entity_id']], 'dose_id': e['entity_id']})

    # patient groups and care providers from the model's phrases
    groups, group_props, group_defs, reading_groups = {}, set(), set(), set()
    group_of = {}
    for e in entities.values():
        if entity_type.get(e['entity_id']) != 'POPULATION':
            continue
        words = re.sub(r'\s+', ' ', e['text']).strip()
        gid = slug(words)
        if not gid or gid in NOT_GROUPS or POINTER_GROUP.match(words):
            continue
        group_of[e['entity_id']] = gid
        groups.setdefault(gid, words.lower())
        group_props.update((gid, p, k, v) for p, k, v in characteristics(words))
        for m in mentions_of[e['fact_id']]:
            if int(m['start']) >= int(e['start']) and int(m['end']) <= int(e['end']):
                kind = path_of(m['cui'], ('condition', 'stage'))
                if kind:
                    group_defs.add((gid, kind, m['cui']))
    for r in l4['level4_assertion_roles.csv']:
        if r['role'] == 'hasPopulation' and r['entity_id'] in group_of:
            reading_groups.add((r['assertion_id'], group_of[r['entity_id']]))
    providers, reading_providers = {}, set()
    readings_of = collections.defaultdict(list)
    for a in l4['level4_assertions.csv']:
        readings_of[a['fact_id']].append(a['assertion_id'])
    for e in entities.values():
        if entity_type.get(e['entity_id']) != 'ACTOR':
            continue
        words = re.sub(r'\s+', ' ', e['text']).strip().lower()
        pid = slug(words)
        if not pid or words in NOT_PROVIDERS:
            continue
        providers.setdefault(pid, words)
        reading_providers.update((a, pid) for a in readings_of[e['fact_id']])
    print(f'readings, claims, doses, groups and providers in {time.time() - start:.0f} s', flush=True)

    # UMLS knowledge and the SNOMED CT links, and the names of every concept the graph points to
    relations, related, definitions, medrt = umls_knowledge(set(linked))
    linked_set = set(linked)  # made once: the SNOMED CT file has about 16,000 rows
    # a SNOMED CT link stays when either end is one of our concepts: a link turned round ("X due to Y" is Y causeOf X) starts
    # at the other concept, and until 2026-11-17 the 264 whose other concept no statement names were dropped
    snomed = [r for r in read('snomed_relations.csv') if r['related_cui'] and (r['cui'] in linked_set or r['related_cui'] in linked_set)]
    relations |= {(r['cui'], r['property'], r['related_cui']) for r in snomed}
    pointed = set(linked) | {c['cui'] for c in candidates} | {c for r in relations for c in (r[0], r[2])} | set(outcome_cuis)
    missing = {c for c in pointed if not names.get(c)}  # until 2026-11-17 an empty name counted as known: 161 nodes showed a code
    names.update(english_names(missing))
    names.update({r['related_cui']: r['related_name'] for r in snomed if r['related_cui'] not in names and r['related_name']})
    sty = type_names(set(linked))
    # MED-RT drug -> drug-class links in broader (a medication of the graph and an [EPC] class the graph already has),
    # then the broader loops (A broader B and B broader A) out, then the concepts the graph holds (named ones)
    medications = {c for c in linked if any(p == 'medication' for p, _ in nodes[c])}
    epc = epc_classes()
    medrt_links = {(d, c) for d, c in medrt if d in medications and c in epc and c in pointed and (d, 'broader', c) not in relations}
    relations |= {(d, 'broader', c) for d, c in medrt_links}
    loops = {(a, b) for a, p, b in relations if p == 'broader' and (b, 'broader', a) in relations}
    relations = {r for r in relations if not (r[1] == 'broader' and (r[0], r[2]) in loops)}
    in_graph = {c for c in pointed if names.get(c)}
    assert {p for _, p, _ in relations} <= set(UMLS_PROPERTIES), {p for _, p, _ in relations} - set(UMLS_PROPERTIES)
    changes = {'medrt_drug_class_links': len(medrt_links), 'broader_loop_links_removed': len(loops),
          'umls_links_left_out_end_not_in_graph': sum(1 for a, _, b in relations if a not in in_graph or b not in in_graph)}
    print(f'UMLS knowledge in {time.time() - start:.0f} s', flush=True)

    medical = sorted({(p, cls, c) for c in linked for p, cls in nodes[c] if cls != 'Outcome'})  # outcome is a role
    changes['outcome_kind_rows_left_out'] = len({c for c in linked for _, cls in nodes[c] if cls == 'Outcome'} | set(outcome_cuis))
    grades_class = sorted({(f['fact_id'], g) for f in facts for v in f['class'].split(';') if (g := grade_class(v))})
    grades_level = sorted({(f['fact_id'], g) for f in facts for g in levels_in(f['level'])})
    recommends = {a['fact_id'] for a in annotations if (a.get('assertion') or {}).get('status') == 'PRESENT'}
    is_rec = {f['fact_id'] for f in facts if is_recommendation(f, f['fact_id'] in recommends)}
    changes['levels_left_out_on_explanations'] = sum(1 for f, _ in grades_level if f not in is_rec)
    grades_level = [(f, g) for f, g in grades_level if f in is_rec]
    page_counts = collections.Counter()
    pages_of_fact = collections.defaultdict(list)
    for row in on_page:
        pages_of_fact[row['fact_id']].append(row['page_id'])
    for x in links:
        for p in pages_of_fact[x['fact_id']]:
            page_counts[(p, x['cui'])] += 1
    changes['code_rows_left_out_concept_not_in_graph'] = sum(1 for c in codes if c['cui'] not in in_graph)
    codes = [c for c in codes if c['cui'] in in_graph]  # until now 17,722 such concepts became nodes with no type
    code_rows = {}
    for c in codes:
        row = code_rows.setdefault((c['terminology'], c['code']), {'terminology': c['terminology'], 'code': c['code'], 'name': ''})
        row['name'] = row['name'] or c['name']
    # the full forms of abbreviations, on the phrases the model marked
    acronyms = json.loads(ACRONYMS.read_text(encoding='utf-8'))['acronyms'] if ACRONYMS.exists() else []
    per_guideline, everywhere = full_forms(facts, guideline, acronyms)
    phrase_full_forms = [{'entity_id': e['entity_id'], 'full_form': full} for e in entities.values()
                         if (full := full_form_of(e['text'], guideline.get(e['fact_id']), per_guideline, everywhere))]
    by_claim = {(c['path'], c['claim_id']): c for c in claims}
    claim_part_rows = {table: [] for table in CLAIM_PART_TABLES.values()}
    seen_parts = set()
    for p in parts:
        assert (p['path'], p['claim_id'], p['property']) not in seen_parts, ('two values for one claim part', p)
        seen_parts.add((p['path'], p['claim_id'], p['property']))
        if p['property'] == 'treatmentConcept':
            by_claim[(p['path'], p['claim_id'])]['treatment_cui'] = p['cui']
        else:
            claim_part_rows[CLAIM_PART_TABLES[p['property']]].append({'path': p['path'], 'claim_id': p['claim_id'], 'cui': p['cui']})
    assert all(c.get('treatment_cui') for c in claims), 'a claim with no treatment'
    for e in l4['level4_entities.csv']:
        e['type'] = entity_type.get(e['entity_id'], '')
    group_values = collections.defaultdict(dict)
    for g, p, _, v in group_props:
        assert GROUP_COLUMNS[p] not in group_values[g], ('two values for one group property', g, p)
        group_values[g][GROUP_COLUMNS[p]] = v
    tables = {
        'guidelines.csv': [{'guideline_id': g, 'title': re.sub(r'_[0-9a-f]{6,}$', '', g).replace('-', ' ').replace('_', ' '),
                            'year': d['year'], 'doc_type': d['doc_type'], 'sha256': d['sha256']} for g, d in sorted(documents.items())],
        'facts.csv': [{'fact_id': f['fact_id'], 'guideline_id': guideline[f['fact_id']], 'text': f['text'], 'kind': f['kind'],
                       'language': f['language']} for f in facts],
        'fact_recommendations.csv': [{'fact_id': f['fact_id']} for f in facts if is_recommendation(f, f['fact_id'] in recommends)],
        'fact_explanations.csv': [{'fact_id': f['fact_id']} for f in facts if not is_recommendation(f, f['fact_id'] in recommends)],
        'fact_sections.csv': [{'fact_id': f['fact_id'], 'section': f['section']} for f in facts if f['section']],
        'fact_text_units.csv': bridges,
        'phrase_full_forms.csv': phrase_full_forms,
        'fact_classes.csv': [{'fact_id': f, 'grade_id': g} for f, g in grades_class],
        'fact_levels.csv': [{'fact_id': f, 'level_id': g} for f, g in grades_level],
        'fact_umls_concepts.csv': [{'fact_id': f, 'cui': c} for f, c in sorted({(x['fact_id'], x['cui']) for x in links})],
        'medical_concepts.csv': [{'kind': p, 'class': cls, 'cui': c, 'name': names.get(c, '')} for p, cls, c in medical],
        'umls_concepts.csv': [{'cui': c, 'name': names.get(c, '')} for c in sorted(pointed) if names.get(c)],
        'umls_semantic_types.csv': [{'cui': c, 'semantic_type': t} for c in linked for t in sorted(sty[c])],
        'umls_definitions.csv': [{'cui': c, 'definition': t, 'source': s} for c, (s, t) in sorted(definitions.items())],
        **{f'umls_{p}.csv': [{'cui': a, 'related_cui': b} for a, q, b in sorted(relations) if q == p and a in in_graph and b in in_graph]
           for p in UMLS_PROPERTIES},
        'codes.csv': list(code_rows.values()),
        'concept_codes.csv': [{'cui': c['cui'], 'terminology': c['terminology'], 'code': c['code']} for c in codes],
        'pages.csv': [{'page_id': p['page_id'], 'guideline_id': p['document'], 'page': p['page'], 'language': p['language'],
                       'text': (SOURCE / p['path']).read_text(encoding='utf-8').strip()} for p in pages],
        'fact_on_page.csv': on_page,
        'page_concepts.csv': [{'link_id': f'{p}_{c}', 'page_id': p, 'cui': c, 'count': n} for (p, c), n in sorted(page_counts.items())],
        'mentions.csv': mentions,
        'mention_candidates.csv': candidates,
        **{k: v for k, v in l4.items() if k in ('level4_entities.csv', 'level4_entity_mentions.csv', 'level4_entity_concepts.csv',
                                                 'level4_assertions.csv', 'level4_relations.csv', 'level4_runs.csv')},
        **{table: [{'assertion_id': r['assertion_id'], 'entity_id': r['entity_id']} for r in l4['level4_assertion_roles.csv']
                   if r['role'] == role] for role, table in ROLE_TABLES.items()},
        'claims.csv': claims,
        **claim_part_rows,  # claim_conditions.csv, claim_outcomes.csv, claim_second_medications.csv
        'doses.csv': doses,
        'medication_doses.csv': medication_doses,
        'patient_groups.csv': [{'group_id': g, 'name': n, **{col: group_values[g].get(col, '') for col in GROUP_COLUMNS.values()}}
                               for g, n in sorted(groups.items())],
        'group_definitions.csv': [{'group_id': g, 'kind': k, 'cui': c} for g, k, c in sorted(group_defs)],
        'reading_groups.csv': [{'assertion_id': a, 'group_id': g} for a, g in sorted(reading_groups)],
        'care_providers.csv': [{'provider_id': p, 'name': n} for p, n in sorted(providers.items())],
        'reading_providers.csv': [{'assertion_id': a, 'provider_id': p} for a, p in sorted(reading_providers)],
    }
    tables['labels.csv'] = labels_of(tables, lambda c: names.get(c, '') or c)
    check_terms(tables)
    TABLES.mkdir(parents=True, exist_ok=True)
    for old in TABLES.glob('*.csv'):
        old.unlink()
    for file, rows in tables.items():
        fields = list(rows[0].keys()) if rows else HEADERS.get(file, ['empty'])
        with (TABLES / file).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: protect(value) for key, value in row.items()} for row in rows)
    return {'rows': {file: len(rows) for file, rows in tables.items()}, 'facts_left_out': dict(why_out),
            'snomed_links': len(snomed), 'tidied': tidied, 'readings_tidied': readings_tidied, 'link_rules': dict(link_rules),
            'outcomes': {'outcome concepts': len(outcome_cuis), 'outcome phrases': len(outcome_phrases),
                         'outcome phrases with no condition, measure or hospital stay inside': sum(1 for e in outcome_phrases if not outcome_of(e))},
            # per_guideline holds only what statements define; everywhere also holds the acronym list (until 2026-11-17 the
            # report counted those 14 as defined by statements: 719 instead of 705)
            'abbreviations': {'defined by statements': len({short for _, short in per_guideline}),
                              'from the acronym list only': len(set(everywhere) - {short for _, short in per_guideline}),
                              'marked phrases with a full form': len(phrase_full_forms)},
            'changes_from_17_nov': changes, 'seconds': round(time.time() - start)}


HEADERS = {'medication_doses.csv': ['cui', 'dose_id'], 'reading_providers.csv': ['assertion_id', 'provider_id'],
           'phrase_full_forms.csv': ['entity_id', 'full_form'],
           **{f'umls_{p}.csv': ['cui', 'related_cui'] for p in UMLS_PROPERTIES},
           **{t: ['assertion_id', 'entity_id'] for t in ROLE_TABLES.values()}}


def check_terms(tables):
    """Every class and property a table names must be in ontology v2, so a typo cannot make a new term."""
    import rdflib
    terms = ontology_terms()
    used = {('class', r['class']) for t in ('medical_concepts.csv', 'claims.csv') for r in tables[t]}
    rr = rdflib.Namespace('http://www.w3.org/ns/r2rml#')
    mapping = rdflib.Graph().parse(MAPPING_FILE, format='turtle')  # the RML file names every class and predicate
    used |= {('class', str(o)[len(TERMS):]) for o in mapping.objects(None, rr['class']) if str(o).startswith(TERMS)}
    used |= {('property', str(o)[len(TERMS):]) for o in mapping.objects(None, rr.predicate) if str(o).startswith(TERMS)}
    assert not list(mapping.objects(None, rr.predicateMap)), 'no predicate may come from a table column'
    unknown = sorted(f'{kind} {name}' for kind, name in used if name not in terms)
    if unknown:
        raise SystemExit('Not in the ontology: ' + ', '.join(unknown))


def run_rdfizer(layer):
    """Stage B: SDM-RDFizer on one mapping file, from the tables folder (the mappings name their sources by file name)."""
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


def run_rdfizer_once():
    """Stage B: SDM-RDFizer once on the one RML file. Each triples map names its named graph (rr:graph), and SDM-RDFizer
    writes it after the triple; the output is split by it into one N-Triples file per layer, so stages C-E work as in v2.
    A triple with no named graph stops the build."""
    LAYER_FILES.mkdir(parents=True, exist_ok=True)
    config = LAYER_FILES / 'guideline_kg.ini'
    config.write_text(CONFIG.format(out=LAYER_FILES.resolve().as_posix(), name='guideline_kg',
                                    mapping=MAPPING_FILE.resolve().as_posix()), encoding='utf-8')
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    done = subprocess.run([sys.executable, '-m', 'rdfizer', '-c', str(config.resolve())], cwd=TABLES, env=env,
                          capture_output=True, text=True, encoding='utf-8', errors='replace')
    (LAYER_FILES / 'guideline_kg.log').write_text(done.stdout + done.stderr, encoding='utf-8')
    raw = LAYER_FILES / 'guideline_kg.nt'
    if done.returncode or not raw.exists():
        raise SystemExit(f'SDM-RDFizer failed (exit {done.returncode}); see {LAYER_FILES / "guideline_kg.log"}')
    with_graph = re.compile(r'^(.*?)\s*<' + re.escape(GRAPH) + r'([a-z]+)>\s*\.\s*$')
    files, no_graph = {}, []
    for line in restore_quotes(raw.read_text(encoding='utf-8')).splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        m = with_graph.match(line)
        if not m or m.group(2) not in LAYERS:
            no_graph.append(line)
            continue
        files.setdefault(m.group(2), []).append(m.group(1) + ' .')
    if no_graph:
        raise SystemExit(f'{len(no_graph)} triples have no named graph, e.g. {no_graph[0][:200]}')
    layer_files = {}
    for layer in LAYERS:
        path = LAYER_FILES / f'{layer}.nt'
        path.write_text('\n'.join(files.get(layer, [])) + '\n', encoding='utf-8')
        layer_files[layer] = path
    return layer_files


def merge(layer_files):
    """Stage C: every layer and the ontology in one N-Quads file; a bad IRI stops the build."""
    import rdflib
    counts, bad = {}, []
    with (OUT / 'guideline_kg.nq').open('w', encoding='utf-8', newline='\n') as out:
        def write(quad):
            if bad_iri(quad):
                bad.append(quad)
            out.write(quad)
        for layer, path in layer_files.items():
            counts[layer] = 0
            with path.open(encoding='utf-8') as f:
                for line in f:
                    quad = as_quad(line, GRAPH + layer)
                    if quad:
                        write(quad)
                        counts[layer] += 1
        lines =[l for l in sorted(rdflib.Graph().parse(ONTOLOGY, format='turtle').serialize(format='nt').splitlines()) if l]
        for line in lines:
            write(as_quad(line, GRAPH + 'ontology'))
        counts['ontology'] = len(lines)
    if bad:
        raise SystemExit(f'{len(bad)} statements have an IRI GraphDB would reject, e.g. {bad_iri(bad[0])}')
    return counts


QUESTIONS = {
    'Recommendations for HFrEF with a Class I grade (first 3)': '''
        SELECT ?text WHERE { ?f a dl:Recommendation ; dl:classOfRecommendation "I" ;
          dl:mentionsConcept <%sconcept/C3839346> ; dl:text ?text } LIMIT 3''' % RESOURCE,
    'What treats HFrEF, from the statements (first 5)': '''
        SELECT DISTINCT ?name WHERE { ?c a dl:TreatmentClaim ; dl:conditionConcept <%sconcept/C3839346> ; dl:treatmentConcept ?t . ?t dl:name ?name } LIMIT 5''' % RESOURCE,
    'Heart is one node with its kinds as types': '''
        SELECT ?type WHERE { <%sconcept/C0018787> a ?type }''' % RESOURCE,
    'What UMLS says dapagliflozin may treat': '''
        SELECT ?name WHERE { <%sconcept/C2353951> dl:mayTreat ?c . ?c dl:name ?name }''' % RESOURCE,
    'Recommendations for pregnant patient groups (first 3)': '''
        SELECT DISTINCT ?text WHERE { ?r dl:forPatientGroup ?g ; dl:readingInStatement ?f . ?g dl:pregnancy "pregnant" .
          ?f dl:text ?text } LIMIT 3''',
    'Readings that say avoid (first 3)': '''
        SELECT ?text WHERE { ?r a dl:RecommendationReading ; dl:advice "avoid" ; dl:readingInStatement ?f . ?f dl:text ?text } LIMIT 3''',
    'MED-RT: the drugs of the SGLT2 inhibitor class': '''
        SELECT ?name WHERE { ?d dl:broader <%sconcept/C3542461> ; dl:name ?name }''' % RESOURCE,
}


def check(layer_files, counts):
    """Stage D: read the layers back (all but the big mentions layer), count classes, compare statement words with the tables,
    and ask the questions above."""
    from rdflib import Graph, Literal, Namespace, RDF
    dl = Namespace(TERMS)
    graph = Graph()
    for layer, path in layer_files.items():
        if layer != 'mentions':
            graph.parse(path, format='nt')
    graph.parse(ONTOLOGY, format='turtle')
    report = {'statements_by_graph': counts, 'statements': sum(counts.values())}
    report['by_class'] = {str(c).rsplit('/', 1)[-1]: sum(1 for _ in graph.subjects(RDF.type, c))
                          for c in sorted(set(graph.objects(None, RDF.type))) if str(c).startswith(TERMS)}
    want = {f'{RESOURCE}fact/{r["fact_id"]}': unprotect(r['text']) for r in read('facts.csv', TABLES)}
    got = {str(s): str(o) for s, o in graph.subject_objects(dl.text)}
    report['statement_words_changed'] = sum(1 for s, t in want.items() if got.get(s) != t)
    report['empty_values'] = sum(1 for o in graph.objects() if isinstance(o, Literal) and not str(o).strip())
    prefixes = f'PREFIX dl: <{TERMS}> '
    report['questions'] = {q: [[str(v) for v in row] for row in graph.query(prefixes + s)] for q, s in QUESTIONS.items()}
    return report


SHAPES = Path(__file__).with_name('shapes') / 'guideline-kg-shapes.ttl'  # the 17 Nov rules in the names of the 29 Nov ontology


def shape_check(layer_files):
    """Stage E (2026-11-17): the SHACL shapes (shapes/digilearn-shapes.ttl, the integrity constraints of Lectures 10-11 of the
    course) over the whole graph: all layers in one graph with the ontology, so sh:class sees the subclasses. One shape at a
    time; per shape, each broken rule with its count and two examples ({} when the shape holds)."""
    try:
        from pyshacl import validate
    except ImportError:
        return 'not checked: pyshacl is not installed in this environment'
    import rdflib
    from rdflib.namespace import RDF
    sh = rdflib.Namespace('http://www.w3.org/ns/shacl#')
    short = lambda node: str(node).replace(RESOURCE, '').replace(TERMS, 'dl:').replace(str(sh), 'sh:')
    data = rdflib.Graph()
    for path in layer_files.values():
        data.parse(path, format='nt')
    data.parse(ONTOLOGY, format='turtle')
    shapes = rdflib.Graph().parse(SHAPES, format='turtle')
    out = {}
    for node_shape in sorted(shapes.subjects(RDF.type, sh.NodeShape), key=str):
        part, todo, seen = rdflib.Graph(), [node_shape], set()
        while todo:  # the shape and every blank node and list under it
            node = todo.pop()
            if node not in seen:
                seen.add(node)
                for p, o in shapes.predicate_objects(node):
                    part.add((node, p, o))
                    if isinstance(o, rdflib.BNode):
                        todo.append(o)
        _, results, _ = validate(data, shacl_graph=part, inference='none', allow_warnings=True)
        rules = collections.defaultdict(list)
        for result in results.subjects(RDF.type, sh.ValidationResult):
            rules[f"{short(results.value(result, sh.resultPath) or '(node)')} | {short(results.value(result, sh.sourceConstraintComponent))}"] \
                .append(short(results.value(result, sh.focusNode)))
        out[short(node_shape).rsplit('/', 1)[-1]] = {rule: {'count': len(nodes), 'examples': nodes[:2]} for rule, nodes in rules.items()}
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    start = time.time()
    report = {'prepared': prepare()}
    print(json.dumps(report['prepared'], indent=1), flush=True)
    layer_files = run_rdfizer_once()  # one RML file, split by named graph
    print(f'SDM-RDFizer done at {time.time() - start:.0f} s', flush=True)
    counts = merge(layer_files)
    print('statements by named graph:', counts, flush=True)
    report['graph'] = check(layer_files, counts)
    report['shapes'] = shape_check(layer_files)
    broken = {s: sum(r['count'] for r in rules.values()) for s, rules in report['shapes'].items() if rules} \
        if isinstance(report['shapes'], dict) else report['shapes']
    print('shapes broken:', broken or 'none', flush=True)
    report['seconds'] = round(time.time() - start)
    (OUT / 'report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report['graph'], indent=1, ensure_ascii=False))
    print(f'Done in {report["seconds"]} s: {OUT / "guideline_kg.nq"}')


if __name__ == '__main__':
    main()
