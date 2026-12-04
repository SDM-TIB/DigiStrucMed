"""Part 2 (agreed 2026-11-18): graph facts -> a checked video script -> a video prompt. Research behind each step:
`Documents/for me/reports/Part 2 script research.md`.

    question -> part 1 graph facts (graph_facts.py) -> code: one slot per fact, in rank order (Cheng 2026, Kasner & Dusek 2022)
    -> writer gpt-oss-20b: one spoken line per slot, no merging (Cheng 2026: best bounded writer of the open models)
    -> code checks: numbers in the fact, caution kept, on-screen words from the line or fact (Devaraj 2022, Ayadi 2026)
    -> judge gpt-oss-120b: the line against ITS OWN fact only (Kamoi 2024; new_judge.py, 1 mistake in 104 code-made tests)
    -> a failed line is rewritten once with the reason, checked again, else dropped (Kamoi 2024, Tyen 2024)
    -> the video prompt, built by code from the kept lines, with each line's guideline source beside it.

Writer and judge are two different models, so the judge never grades its own writing (Huang 2024, Ji 2026).
Both run on Groq's free plan; every call is cached, so a question asked again costs nothing."""
import difflib
import json
import os
import re
import time

from .text_tools import json_object
from .new_judge import judge_line

WRITER_MODEL, JUDGE_MODEL = 'openai/gpt-oss-20b', 'openai/gpt-oss-120b'
GROQ = 'https://api.groq.com/openai/v1'
MOST_WORDS, SCREEN_WORDS = 18, 6
MOST_LINES = 6  # about 45 seconds of speech with the opening and closing (agreed length 2026-11-18)
KEPT = ('SUPPORTED', 'NO_CLAIM')
# "one" is left out: "one thing you can do" is no number.
NUMBER_WORDS = {w: str(n) for n, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve'.split()) if w != 'one'}
# A fact that only allows or suggests something; the line must not turn it into a must. General words, not per relation.
CAUTION_IN_FACT = re.compile(r'\b(may|might|could|consider(?:ed)?|optional|can be)\b', re.I)
CAUTION_IN_LINE = re.compile(r'\b(may|might|could|can|consider|considered|possibly|option|options|sometimes|talk|ask|discuss)\b', re.I)
SMALL = set('a an the and or of to in on for with by is are be your you it this that at as from after before'.split())
# Opening and closing are written by code: the writer kept putting claims in them ("how it helps your heart"), and fixed
# words need no judge call (TFTS: code owns what recurs).
OPENING = "Hello. Let's look at what the heart guidelines say about your question."
# A "what is" answer comes from MedlinePlus, not from the guidelines, so it opens without naming them (approved 21 Nov 2026).
OPENING_DEFINITION = "Hello. Let's look at what this means."
# The closing fits the question (approved by Diya 2026-11-21): code picks one fixed sentence by question type, the first
# type whose words appear in the question (whole words, a plural "s" allowed). No AI writes it, so it holds no claim.
CLOSINGS = [
    ('symptoms', "If your symptoms get worse, contact your care team straight away.",
     ['symptom', 'sign', 'warning', 'worse', 'worsening', 'breathless', 'breathlessness', 'short of breath', 'shortness of breath',
      'swelling', 'swollen', 'pain', 'chest pain', 'dizzy', 'dizziness', 'faint', 'fainting', 'cough', 'weight gain', 'tired',
      'tiredness', 'palpitation']),
    ('medicines', "Talk to your care team before you change how you take your medicines.",
     ['medicine', 'medication', 'pill', 'tablet', 'dose', 'side effect', 'beta-blocker', 'beta blocker', 'ace inhibitor',
      'arni', 'sglt2', 'sglt2 inhibitor', 'mra', 'diuretic', 'water pill', 'sacubitril', 'valsartan', 'spironolactone',
      'eplerenone', 'dapagliflozin', 'empagliflozin', 'furosemide', 'digoxin', 'statin']),
    ('daily life', "Your care team can tell you what is right for you.",
     ['drive', 'driving', 'car', 'work', 'working', 'job', 'travel', 'travelling', 'traveling', 'fly', 'flying', 'holiday',
      'sport', 'exercise', 'exercising', 'swim', 'swimming', 'alcohol', 'drink', 'drinking', 'smoke', 'smoking', 'sex']),
]
CLOSING_OTHER = "Your care team can tell you what this means for you."


def closing_for(question):
    """The fixed closing sentence for this question, and its type."""
    low = question.lower()
    for kind, sentence, words in CLOSINGS:
        if any(re.search(r'\b' + re.escape(w) + r's?\b', low) for w in words):
            return sentence, kind
    return CLOSING_OTHER, 'other'
# An abbreviation as guidelines write it: two or more capitals, maybe with digits or small letters (HFrEF, SGLT2i, ALVD).
ABBREVIATION = re.compile(r'\b[A-Za-z0-9]*[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b')

WRITER = '''You write the spoken lines of a short patient-education video. A friendly heart doctor sits with the patient and explains, speaking to them as "you".

The patient asked: "{question}"

Below are numbered items chosen by code: guideline facts, and dictionary definitions (UMLS) of words in the question. Write one spoken line for each item you use.
Make the lines a short, clear talk, listed in the order they are spoken:
  a. What it is: if a definition would help the patient understand the answer, start with one plain line from it.
  b. The answer: the facts that answer the question. When facts are about different situations (for example different reasons for getting a device), make each line open with its situation in words the patient understands ("If you got your ICD after ..."), so the patient hears which answer is theirs.
  c. What you can do: a fact about what the patient can do, if there is one.
Rules:
1. A line says what its one item says, in plain words, and nothing more: no other medical facts, numbers, medicine names or advice from your own knowledge, even when you are sure they are true.
2. Keep the item's group ("people with ...", "after ...") and its caution ("may", "can be considered").
3. A line has at most {most} words and sounds like a doctor talking to a patient, not like a guideline. Use everyday words a patient knows instead of technical terms ("task force", "system integrity check", "prognosis", "cessation", "obligatory"), meaning exactly the same. Do not copy the guideline sentence.
   Prefer what the item itself says over a technical label: for "secondary prevention ... after the index arrhythmia", say "after your heart rhythm problem", not "secondary prevention". An item may say what a technical word means (from the graph's medical dictionary, in brackets after it); then say that meaning in plain words instead of the word. Never explain a technical word from your own knowledge: if no item explains it and a patient would not understand it, leave that item out and say why.
   Abbreviations: an item may say what an abbreviation means (from the knowledge graph); then say that meaning in plain words. Never guess what an abbreviation means: if the item does not say, keep the abbreviation as written or leave the item out.
4. Never join two items in one line.
5. Use at most {lines} items: the ones that best answer the patient's question. Skip the others and say why, for example:
   - it does not help answer the question, or it is a table fragment;
   - it says the same as a fact you already used (name that fact). A fact about a different situation (after a shock, after a device replacement, for another group) is not the same: use it if it helps answer the question;
   - it is mainly about a different topic than the question, even if it also mentions the topic (for example a blood pressure target in a video about smoking);
   - it gives a different number or rule for the same situation as another fact (a conflict, not a duplicate; name that fact). Say only one, so the video never tells the patient two different things: use the guideline's own advice ("should", "is recommended", "the task force recommends") and skip a fact that only reports what others did or used to do ("most societies recommended", "previously", "on the basis of these data").
6. on_screen_text: at most {screen} words, taken from that line.
7. visual: what the doctor shows or does at that moment (for example points to a heart model, holds up a calendar), with no words or numbers in it. Never show the thing the line says not to do.

Items:
{slots}

Answer with JSON only, lines in the order they are spoken ("fact" is the item number):
{{"title": "...", "lines": [{{"fact": <number>, "narration": "...", "on_screen_text": "...", "visual": "..."}}], "skipped": [{{"fact": <number>, "why": "..."}}]}}'''
PLAIN_WORDS = '''Below are spoken lines of a patient-education video; under each is the item it must stay true to. Rewrite each line so that a patient with no medical training understands every word.
- Replace technical words and labels with everyday words, using only what the item itself says, including the meanings given in brackets from the graph's medical dictionary (for example "smoking cessation" -> "stopping smoking"; "hypotension" -> "low blood pressure"; "after the index arrhythmia" -> "after your heart rhythm problem"). Never explain a word from your own knowledge; if the item gives no plain way to say it, keep the word.
- A definition line says only the main point of the definition, in a few plain words, not every detail.
- Keep every number, group ("people with ...", "after ...") and caution ("may", "can be considered"). Add nothing.
- At most {most} words, spoken to the patient as "you". on_screen_text: at most {screen} words, taken from the new line.

{items}

Answer with JSON only: {{"lines": [{{"fact": <number>, "narration": "...", "on_screen_text": "..."}}]}}'''
REPAIR = '''Some lines of your patient-education video did not pass the fact check. Rewrite only these lines, with the same rules:
a line says only what its own fact says, keeps the fact's group and caution, adds no number or medicine the fact does not
have, and has at most {most} words. It sounds like a doctor talking to a patient, in everyday words a patient with no
medical training understands, not like the guideline sentence: keep the plain words of your line and change only what the
problem names; never bring back a technical word your line had already put in plain words. Use only what the fact says,
including the meanings in brackets. Never guess what an abbreviation means: use only a meaning the fact gives, or keep the
abbreviation as written. on_screen_text has at most {screen} words, taken from the new line.

{items}

Answer with JSON only: {{"lines": [{{"fact": <number>, "narration": "...", "on_screen_text": "..."}}]}}'''
VIDEO_PROMPT = '''Create a calm patient-education video, about {seconds} seconds long, that answers this patient question: "{question}"

STRICT RULE - this is a medically fact-checked script:
- Use the narration EXACTLY as written below, word for word, in this order. Do not add, remove, reword, shorten or paraphrase any sentence.
- Do not add any other spoken words: no extra greeting, intro, outro, summary or call to action.
- Do not add any medical facts, numbers, statistics or claims anywhere (narration, captions, on-screen text or pictures).
- Captions must match the narration exactly.
- On-screen headings must be exactly the texts given below. No other words, numbers or medicine names on screen, apart from the captions.
- Keep the same people and the same room in every scene.

{scenes}

Voice: one calm, warm, clear English voice, the same in every scene. Very soft background music or none.
Look: a friendly doctor explains this to a patient in a calm consultation room; reassuring, easy to follow for patients.'''


# ---- models ------------------------------------------------------------------------------------------------------------------

class EmptyAnswer(ValueError):
    """The model sent back no text: gpt-oss can spend its whole token allowance on thinking."""


class GroqModel:
    """gpt-oss on Groq's free plan through the OpenAI client. Counts the tokens Groq reports, waits out the per-minute limit
    (429 with retry-after is handled by the client; 413 "Limit 8000, Requested ..." has none, so it waits a minute), and stops
    with a clear message at the daily limit, because a live demo must not hang for hours."""
    window_seconds = 60

    def __init__(self, model, api_key=None, client=None, extra=None, retry_empty=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=GROQ, api_key=api_key or os.environ['GROQ_API_KEY'], max_retries=8)
        self.client, self.model = client, model
        self.extra = extra or {}  # e.g. {'reasoning_effort': 'low'}: long prompts can use up the answer on thinking
        # Settings for one more try when an answer comes back empty, e.g. {'reasoning_effort': 'low'}: thinking less leaves
        # room for the answer. None: no second try.
        self.retry_empty = retry_empty
        self.tokens, self.calls = 0, 0

    def generate(self, prompt, system=None, temperature=0, top_p=1.0):
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}]
        content = self.ask(messages, temperature, top_p, self.extra)
        if not content.strip() and self.retry_empty:
            content = self.ask(messages, temperature, top_p, {**self.extra, **self.retry_empty})
        if not content.strip():
            raise EmptyAnswer('The model returned an empty answer')
        return content.strip()

    def ask(self, messages, temperature, top_p, extra):
        """One call to the model, with the waits described above. Returns its text, '' when there is none."""
        for attempt in range(4):
            try:
                answer = self.client.chat.completions.create(model=self.model, messages=messages, temperature=temperature,
                                                             top_p=top_p, max_tokens=4096, **extra)
                break
            except Exception as error:
                text = str(error)
                if 'per day' in text:
                    raise RuntimeError(f'Groq daily token limit reached for {self.model}; it frees up over the next 24 hours.') from error
                if getattr(error, 'status_code', None) != 413 or attempt == 3:
                    raise
                time.sleep(self.window_seconds)
        usage = getattr(answer, 'usage', None)
        self.tokens += getattr(usage, 'total_tokens', 0) or 0
        self.calls += 1
        return answer.choices[0].message.content or ''


class DiskCache:
    """Answers a question asked before from disk, so a rehearsed demo question costs no tokens."""
    def __init__(self, llm, path):
        import hashlib
        import threading
        self.llm, self.path, self.hash, self.lock = llm, path, hashlib.sha256, threading.Lock()
        self.cache = {}
        if path.exists():
            for row in path.read_text(encoding='utf-8').splitlines():
                row = json.loads(row)
                self.cache[row['key']] = row['answer']

    def generate(self, prompt, system=None, **sampling):
        key = self.hash(json.dumps([self.llm.model, prompt, system, sorted(sampling.items())]).encode('utf-8')).hexdigest()
        if key not in self.cache:
            answer = self.llm.generate(prompt, system=system, **sampling)
            with self.lock:
                self.cache[key] = answer
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open('a', encoding='utf-8') as f:
                    f.write(json.dumps({'key': key, 'answer': answer}, ensure_ascii=False) + '\n')
        return self.cache[key]


def used(llm):
    """Tokens the model behind any wrappers has used so far (cached answers cost none)."""
    while llm is not None and not hasattr(llm, 'tokens'):
        llm = getattr(llm, 'llm', None)
    return getattr(llm, 'tokens', None)


# ---- 1. slots (code) ---------------------------------------------------------------------------------------------------------

def graph_abbreviations(query=None):
    """Abbreviation -> its full form, from the graph's own abbreviation marks (dl:fullForm), or None when the graph gives it
    two different meanings (VA: "veno-arterial" 94 times, "ventricular arrhythmia" 16): then nobody may expand it. Spelling
    variants of one meaning ("HF with reduced ejection fraction", "heart failure with reduced ejection fraction") share most
    words and count as one. A form used for under a tenth of the marks is left out."""
    from collections import Counter, defaultdict
    from . import graph_facts as gf
    rows = (query or gf.sparql)(gf.PREFIX + 'SELECT ?s ?full (COUNT(?e) AS ?n) WHERE { ?e dl:fullForm ?full ; dl:surfaceForm ?s } '
                                             'GROUP BY ?s ?full')
    forms = defaultdict(Counter)
    for row in rows:
        forms[row['s'].strip()][row['full'].strip()] += int(row['n'])
    meaning = {}
    for abbreviation, counts in forms.items():
        total = sum(counts.values())
        common = [form for form, n in counts.most_common() if n >= total / 10]
        top = set(plain(common[0]))
        same = all(len(top & set(plain(form))) / len(top | set(plain(form))) >= 0.5 for form in common[1:])
        meaning[abbreviation] = common[0] if same else None
    return meaning


def abbreviations_in(text, meanings):
    return {a: meanings[a] for a in dict.fromkeys(ABBREVIATION.findall(text)) if a in meanings}


# A short form as a spoken line may say it, with a hyphenated capital tail ("ACE-I"). Used for spoken lines only, so the
# slots and the prompts stay as they were.
SHORT_FORM = re.compile(r'(?<![\w-])[A-Za-z0-9]*[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*(?:-[A-Z][A-Za-z0-9]*)*(?!\w)')


def typed_by_patient(short, question):
    """A short form the patient wrote in the question ("ICD", "sglt2"), or its plural: the patient knows it, so it stays."""
    words = set(re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', (question or '').lower()))
    low = short.lower()
    return low in words or (low.endswith('s') and low[:-1] in words)


def spell_out(text, meanings, question=''):
    """1 Dec 2026: each short form in a spoken line becomes the graph's own meaning of it (dl:fullForm, the meaning the
    writer and the judge already see), so the patient hears words and the voice never reads "HF" as "H-Chef". Short forms
    inside a meaning are spelled out too (HFpEF -> "HF with preserved ejection fraction" -> "heart failure with preserved
    ejection fraction"). Nothing is guessed: a short form with two meanings in the graph, or none, stays (code_checks
    reports it), and so does one the patient typed. Returns the new text and [(short form, what it became)]."""
    meanings = meanings or {}

    def full(short, depth=0):
        if depth > 3 or typed_by_patient(short, question) or not meanings.get(short):
            return None
        return SHORT_FORM.sub(lambda m: full(m.group(0), depth + 1) or m.group(0), meanings[short])

    swaps = []

    def swap(match):
        new = full(match.group(0))
        if new is None:
            return match.group(0)
        before = text[:match.start()]
        if not before.strip() or re.search(r'[.!?]\s*$', before):   # a sentence starts with it
            new = new[:1].upper() + new[1:]
        swaps.append((match.group(0), new))
        return new

    return SHORT_FORM.sub(swap, text), swaps


def unexplained_short_forms(text, meanings, question=''):
    """Short forms in a spoken line that the graph cannot spell out (two meanings, or none) and the patient did not type:
    the patient would not understand them and the voice may misread them (agreed 1 Dec 2026: such a line gets its one
    rewrite, and is removed if it still has one)."""
    return [s for s in dict.fromkeys(SHORT_FORM.findall(text)) if not typed_by_patient(s, question) and not (meanings or {}).get(s)]


def spelled(line, meanings, question):
    """Spells out the line's short forms and records the change, so the page shows it. The judge checks the line after
    this, so a spelled-out line is checked like any other."""
    new, swaps = spell_out(line['narration'], meanings, question)
    if swaps:
        line.setdefault('changes', []).append({
            'step': 'spelled out', 'before': line['narration'], 'after': new,
            'why': '; '.join(f'"{s}" → "{f}"' for s, f in dict.fromkeys(swaps)) + " (the graph's own meanings)."})
        line['narration'] = new


def slots_of(facts, meanings=None, definitions=None):
    """One slot per part-1 fact, in rank order. The statement is the guideline's own sentence; code adds what kind it is,
    its grade, its source, whether it is only a "may" (so the caution check knows), and what its abbreviations mean
    according to the graph. Then one slot per UMLS definition of a question concept (part 1's `definitions`), numbered
    after the facts: the writer may use one for a plain "what it is" line, checked against the definition like a fact."""
    slots = []
    for n, fact in enumerate(facts, 1):
        statement = fact.get('statement') or re.search(r'statement: "(.*)"', fact['text'], re.S).group(1)
        grade = ', '.join(x for x in ([f'Class {c}' for c in fact.get('classes', [])] + [f'Level {lv}' for lv in fact.get('levels', [])]) if x)
        slots.append({'n': n, 'fact': fact['fact'], 'statement': statement,
                      'kind': 'recommendation' if fact.get('recommendation') else 'explanation', 'grade': grade,
                      'source': '; '.join(x for x in (fact.get('guideline', ''), ', '.join(f'p. {p}' for p in fact.get('pages', []))) if x),
                      'caution': bool(CAUTION_IN_FACT.search(statement)), 'abbreviations': abbreviations_in(statement, meanings or {}),
                      'terms': [{'term': t['term'], 'definition': t['definition']} for t in fact.get('terms', [])]})
    if not slots:
        return slots  # a definition alone never makes a video
    for d in definitions or []:
        text = re.sub(r'\s+', ' ', str(d.get('definition') or '')).strip()
        if text:
            slots.append({'n': len(slots) + 1, 'fact': f'definition/{d["cui"]}', 'statement': text, 'kind': 'definition',
                          'term': d.get('name') or d['cui'], 'grade': '', 'source': f'UMLS definition of "{d.get("name") or d["cui"]}"',
                          'caution': bool(CAUTION_IN_FACT.search(text)), 'abbreviations': abbreviations_in(text, meanings or {})})
    return slots


SPOKEN_DEFINITIONS = {'MEDLINEPLUS'}  # the only definition source a "what is" video speaks (see definition_slots)
LONGEST_PART = 35   # words; a longer "sentence" in a MedlinePlus summary is nearly always list items glued together


def definition_parts(text):
    """The "What is X?" part of a MedlinePlus summary, cut into sentences, each one slot. The summary's own headings are
    questions: the first one is skipped and the next one ends the part.

    The part also ends at its first list (22 Nov 2026): the graph's text lost the list marks, so where the items end
    cannot be known. A list kept as one slot gave a clipped line ("right side weak, left side weak or stiff, left-sided
    common"), and items without a full stop ran on into the next heading, leaving "... can lead to:" alone. So the
    sentences before the first list are spoken, and nothing from the list on: the part stops at a sentence ending in ':'
    or a "sentence" longer than LONGEST_PART words. In the 3,754 MedlinePlus summaries of UMLS 2026AB, 840 had a list part
    (up to 928 words); with this rule 128 give no part at all, so no video, rather than a clipped one."""
    text = re.sub(r'\s+([,.;:!?])', r'\1', re.sub(r'\s+', ' ', str(text or ''))).strip()
    parts = []
    for sentence in re.split(r'(?<=[.?!:])\s+(?=[A-Z])', text):
        if sentence.endswith('?'):
            if parts:
                break
            continue
        if sentence.endswith(':') or len(sentence.split()) > LONGEST_PART:
            break
        parts.append(sentence)
    return parts


def definition_slots(definition, meanings=None):
    """For a "what is X?" question: one slot per part of X's definition, and only when the definition is from MedlinePlus.
    Its summaries are written by the U.S. National Library of Medicine for patients and are public domain; the graph's
    MEDLINEPLUS definitions are those summaries (checked 21 Nov 2026 against UMLS MRDEF and medlineplus.gov). Definitions
    from other UMLS sources are not spoken until their reuse terms are checked."""
    if not definition or definition.get('source') not in SPOKEN_DEFINITIONS:
        return []
    name = definition.get('name') or definition['cui']
    return [{'n': n, 'fact': f'definition/{definition["cui"]}/{n}', 'statement': part, 'kind': 'definition', 'term': name,
             'grade': '', 'source': f'MedlinePlus definition of "{name}"', 'caution': bool(CAUTION_IN_FACT.search(part)),
             'abbreviations': abbreviations_in(part, meanings or {})}
            for n, part in enumerate(definition_parts(definition.get('definition')), 1)]


def meaning_note(slot):
    """What the slot's abbreviations and technical words mean, as the graph says, for the writer and the judge: the writer
    may say a word in plain words only through this meaning, and the judge sees the same meaning when it checks the line."""
    notes = [f'{a} means {full}' if full else f'{a}: two meanings in the graph, keep it as written'
             for a, full in slot.get('abbreviations', {}).items()]
    notes += [f'"{t["term"]}" means: {t["definition"]}' for t in slot.get('terms', [])]
    return f' ({"; ".join(notes)})' if notes else ''


def evidence(slot):
    """The text the judge sees: the guideline sentence and the graph's meaning of its abbreviations."""
    return slot['statement'] + meaning_note(slot)


def slot_lines(slots):
    kind = lambda s: f'definition of "{s["term"]}"' if s['kind'] == 'definition' else s['kind']
    return '\n'.join(f'{s["n"]}. [{kind(s)}{", " + s["grade"] if s["grade"] else ""}{", a may: keep the caution" if s["caution"] else ""}] '
                     f'{s["statement"]}{meaning_note(s)}' for s in slots)


# ---- 3. code checks ----------------------------------------------------------------------------------------------------------

def numbers(text):
    found = re.findall(r'\d+(?:[.,]\d+)?', text)
    found += [NUMBER_WORDS[w] for w in re.findall(r'[a-z]+', text.lower()) if w in NUMBER_WORDS]
    return {n.replace(',', '.') for n in found}


def plain(text):
    return [w for w in re.findall(r'[a-z0-9]+', text.lower())]


def stem(word):
    if word == 'not':  # "No driving" on screen for "Do not drive" spoken
        return 'no'
    word = word[:-1] if len(word) > 3 and word.endswith('s') else word
    word = word[:-3] if len(word) > 5 and word.endswith('ing') else word
    return word[:-1] if len(word) > 3 and word.endswith('e') else word  # "drive" and "driving" both give "driv"


def code_checks(line, slot, question='', meanings=None):
    """Problems a program can see without a model. Each is a reason the judge would also give, found for free. With the
    graph's `meanings`, a short form it cannot spell out is a problem too (the patient's own short forms excepted)."""
    problems = []
    narration = str(line.get('narration') or '').strip()
    if not narration:
        return ['The line is empty.']
    if len(narration.split()) > MOST_WORDS + 4:
        problems.append(f'The line has {len(narration.split())} words; at most {MOST_WORDS} are allowed.')
    extra = numbers(narration) - numbers(slot['statement'])
    if extra:
        problems.append(f'Numbers not in the fact: {", ".join(sorted(extra))}.')
    if slot['caution'] and not CAUTION_IN_LINE.search(narration):
        problems.append('The fact only says "may" or "can be considered"; the line states it as certain.')
    for abbreviation, full in slot.get('abbreviations', {}).items():
        if full is None and abbreviation not in narration:
            problems.append(f'The graph gives {abbreviation} two meanings, so the line must keep it as written.')
    left = unexplained_short_forms(narration, meanings, question) if meanings is not None else []
    if left:
        problems.append(f'The line has a short form the graph cannot spell out: {", ".join(left)}. Say it without the short '
                        'form, or leave the item out.')
    if slot.get('kind') == 'definition' and names_term(slot['statement'], slot.get('term')) and not names_term(narration, slot['term']):
        # 21 Nov 2026: "Heart failure means your heart can't pump enough ..." became "Your heart can't pump enough ...",
        # a claim about the viewer's own heart, and the judge passed it
        problems.append(f'The definition says what "{slot["term"]}" means, so the line must name "{slot["term"]}" too.')
    return problems


def names_term(text, term):
    """Whether the words of `term` stand together in `text` (a plural or other ending allowed): "Heart failure means" names
    "Heart failure"; "Your heart can't pump" does not."""
    want = [stem(w) for w in plain(term or '')]
    have = [stem(w) for w in plain(text)]
    return bool(want) and any(have[i:i + len(want)] == want for i in range(len(have) - len(want) + 1))


def screen_problem(line, slot):
    """On-screen text is checked by code only: short, and every word comes from its line or its fact."""
    screen = str(line.get('on_screen_text') or '').strip()
    if not screen:
        return None
    if len(screen.split()) > SCREEN_WORDS + 2:
        return 'too long'
    allowed = {stem(w) for w in plain(line.get('narration', '')) + plain(evidence(slot))}
    new = [w for w in plain(screen) if w not in SMALL and stem(w) not in allowed]
    return f'words not in the line or fact: {", ".join(new)}' if new else None


# ---- 4. judge ----------------------------------------------------------------------------------------------------------------

def judge(judge_llm, line, slot, question, previous, meanings=None):
    """Code checks first; only a line they pass goes to the judge, and the judge sees only this line's own fact."""
    problems = code_checks(line, slot, question, meanings)
    if problems:
        return {'label': 'NOT_SUPPORTED', 'why': ' '.join(problems), 'decided_by': 'code check'}
    return judge_line(judge_llm, line['narration'], [evidence(slot)], topic=question, previous=previous)


def why_failed(verdict):
    """The check's reason in plain words, written by code from the verdict (no model): what the page and the video report
    show when a line is rewritten or removed."""
    v = verdict or {}
    why, by, label = str(v.get('why') or v.get('reason') or '').strip(), v.get('decided_by'), v.get('label')
    if by == 'second question':
        named = why.split('named: ', 1)[1] if 'named: ' in why else ''
        words = list(dict.fromkeys(w.strip() for w in named.split(';') if w.strip() and w.strip() != 'no readable answer'))
        if words:
            return ('The line says more than its fact: ' + ', '.join(f'"{w}"' for w in words) +
                    (' is' if len(words) == 1 else ' are') + ' not in the fact.')
        return 'Asked again in three ways, the judge said the line adds something the fact does not say.'
    if by == 'quote check':
        return 'The judge could not show the words in the fact that support the line (its quote is not in the fact).'
    if by == 'code check':
        return why if why and why != 'empty' else 'The line was empty.'
    if label == 'ERROR':
        return 'The judge gave no readable answer.'
    if label == 'CONTRADICTED':
        return 'The judge found that the fact says the opposite' + (f': {why}' if why else '.')
    return 'The judge found that the fact does not say this' + (f': {why}' if why else '.')


def simpler_words(before, after):
    """What the plain-words pass changed, as "old words" -> "new words" (code compares the two lines)."""
    a, b = re.findall(r"[\w'’-]+", before), re.findall(r"[\w'’-]+", after)
    swaps = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=[w.lower() for w in a], b=[w.lower() for w in b]).get_opcodes():
        if op == 'replace':
            swaps.append(f'"{" ".join(a[i1:i2])}" → "{" ".join(b[j1:j2])}"')
        elif op == 'delete':
            swaps.append(f'left out "{" ".join(a[i1:i2])}"')
        elif op == 'insert':
            swaps.append(f'added "{" ".join(b[j1:j2])}"')
    if not swaps:
        return 'Only small changes in punctuation.'
    return '; '.join(swaps[:4]) + (' …' if len(swaps) > 4 else '') + '.'


def judge_plain(judge_llm, sentence, question, previous):
    """Opening and closing must hold no medical claim: the judge sees no facts, so any claim fails."""
    if not str(sentence or '').strip():
        return {'label': 'NOT_SUPPORTED', 'why': 'empty', 'decided_by': 'code check'}
    return judge_line(judge_llm, sentence, [], topic=question, previous=previous)


# ---- the run -----------------------------------------------------------------------------------------------------------------

def read_lines(answer, slots):
    """The writer's lines, kept only when they name a real slot, at most one line per slot, in the order the writer gives
    (it orders them as a talk: what it is, the answer, what to do)."""
    by_n = {s['n']: s for s in slots}
    seen, lines = set(), []
    for item in (answer or {}).get('lines', []) or []:
        n = item.get('fact') if isinstance(item, dict) else None
        n = int(n) if str(n).isdigit() else None
        if n in by_n and n not in seen:
            seen.add(n)
            lines.append({'slot': n, 'narration': str(item.get('narration') or '').strip(),
                          'on_screen_text': str(item.get('on_screen_text') or '').strip(), 'visual': str(item.get('visual') or '').strip()})
    return lines


def plain_words(writer, lines, by_n):
    """One writer call that rewrites the wording of every line for patients (Devaraj et al.: simplifying is where facts get
    lost, so the judge checks the simplified line, not the draft). Returns {slot: line}; a missing answer keeps the draft."""
    if not lines:
        return {}
    items = '\n\n'.join(f'{line["slot"]}. Line: "{line["narration"]}"\n   Item ({by_n[line["slot"]]["kind"]}): "{evidence(by_n[line["slot"]])}"'
                        for line in lines)
    answer = json_object(writer.generate(PLAIN_WORDS.format(items=items, most=MOST_WORDS, screen=SCREEN_WORDS)))
    return {line['slot']: line for line in read_lines(answer, list(by_n.values()))}


def build_prompt(question, scenes):
    if not any(scene['medical'] for scene in scenes):
        return None
    blocks, spoken = [], 0
    for number, scene in enumerate(scenes, 1):
        spoken += len(scene['narration'].split())
        lines = [f'Scene {number}']
        if scene.get('on_screen_text'):
            lines.append(f'Heading: "{scene["on_screen_text"]}"')
        lines.append(f'Narration: "{scene["narration"]}"')
        if scene.get('visual'):
            lines.append(f'Visual: {scene["visual"]}')
        blocks.append('\n'.join(lines))
    seconds = round(spoken / 2.5) + 2 * len(scenes)  # 150 spoken words a minute, plus a short pause per scene
    return VIDEO_PROMPT.format(seconds=seconds, question=question.replace('"', "'"), scenes='\n\n'.join(blocks))


def run(question, part1, writer, judge_llm, progress=lambda event: None, meanings=None):
    """part1: the record of graph_facts.run for this question; meanings: graph_abbreviations(). Returns everything the page
    shows."""
    started, spent = time.perf_counter(), (used(writer) or 0, used(judge_llm) or 0)
    record = {'question': question, 'part1': part1, 'status': 'started'}
    asked = part1.get('definition_of') if part1.get('question_type') == 'definition' else None
    slots = definition_slots(asked, meanings) if asked else slots_of(part1.get('facts', []), meanings, part1.get('definitions'))
    record['slots'] = slots
    progress({'step': 'facts', 'slots': slots, 'concepts': part1.get('concepts', []), 'funnel': part1.get('funnel'),
              'queries': part1.get('queries', []), 'question_type': part1.get('question_type'), 'definition_of': asked,
              'graph': [{'n': n, 'joins': f.get('joins', []), 'hops': f.get('hops', 0), **f.get('graph', {})}   # for the picture
                        for n, f in enumerate(part1.get('facts', []), 1)]})
    if not slots:
        if asked:
            name = asked.get('name') or asked['words']
            record.update(status='no_definition', why=(
                f'The graph has no definition of "{name}".' if not asked.get('definition') else
                f'The graph\'s definition of "{name}" is from {asked.get("source") or "an unknown source"}, not from '
                'MedlinePlus; only MedlinePlus definitions are spoken in a video.'))
        else:
            record.update(status='no_facts', why='The graph has no fact for this question, so nothing medical can be said.')
        progress({'step': 'done', 'record': record})
        return record

    progress({'step': 'writing'})
    raw = writer.generate(WRITER.format(question=question, slots=slot_lines(slots), most=MOST_WORDS, screen=SCREEN_WORDS, lines=MOST_LINES))
    answer = json_object(raw)
    if answer is None:
        record.update(status='no_script', why='The writer gave no readable answer.', writer_answer=raw)
        progress({'step': 'done', 'record': record})
        return record
    lines = read_lines(answer, slots)[:MOST_LINES]  # the cap holds even if the writer writes more
    by_n = {s['n']: s for s in slots}
    plainer = plain_words(writer, lines, by_n)  # a second pass only for wording; the judge still checks every line
    for line in lines:
        new = plainer.get(line['slot'])
        if new and new['narration']:
            line['draft'] = line['narration']
            line.update(narration=new['narration'], on_screen_text=new['on_screen_text'] or line['on_screen_text'])
            if line['draft'] != line['narration']:   # every change keeps its step, before, after and a plain reason
                line['changes'] = [{'step': 'plain words', 'before': line['draft'], 'after': line['narration'],
                                    'why': simpler_words(line['draft'], line['narration'])}]
    for line in lines:   # code, no model: short forms become the graph's meanings before the judge sees the line
        spelled(line, meanings, question)
    record.update(title=str(answer.get('title') or ''), skipped=[s for s in answer.get('skipped', []) or [] if isinstance(s, dict)])
    progress({'step': 'written', 'lines': lines, 'skipped': record['skipped']})

    opening, (closing, closing_kind) = OPENING_DEFINITION if asked else OPENING, closing_for(question)
    record['closing_kind'] = closing_kind
    record['opening'] = {'sentence': opening, 'label': 'NO_CLAIM', 'why': 'Fixed words written by code.', 'decided_by': 'code'}
    progress({'step': 'checked', 'part': 'opening', 'result': record['opening']})

    previous = opening
    for line in lines:
        slot = by_n[line['slot']]
        line['verdict'] = judge(judge_llm, line, slot, question, previous, meanings)
        line['status'] = 'kept' if line['verdict']['label'] in KEPT else 'failed'
        if line['status'] == 'failed':
            line['verdict']['plain'] = why_failed(line['verdict'])
        progress({'step': 'checked', 'part': 'line', 'line': line})
        previous = line['narration']

    failed = [line for line in lines if line['status'] == 'failed']
    if failed:
        progress({'step': 'rewriting', 'lines': [line['slot'] for line in failed]})
        items = '\n\n'.join(f'Fact {line["slot"]}: "{evidence(by_n[line["slot"]])}"\nYour line: "{line["narration"]}"\n'
                            f'Problem: {line["verdict"].get("why")}' for line in failed)
        try:
            rewrite, no_line = json_object(writer.generate(REPAIR.format(items=items, most=MOST_WORDS, screen=SCREEN_WORDS))), \
                'The rewrite gave no line for this fact.'
        except EmptyAnswer:  # nothing came back, even after a second try: the failed lines are dropped, the kept ones stay
            rewrite, no_line = None, 'The rewrite came back empty.'
        fixed = {line['slot']: line for line in read_lines(rewrite, slots)}
        for line in failed:
            new = fixed.get(line['slot'])
            line['first_try'] = {'narration': line['narration'], 'verdict': line['verdict']}
            reason, changes = why_failed(line['verdict']), line.setdefault('changes', [])
            if new is None:
                line['status'] = 'dropped'
                line['verdict'] = {**line['verdict'], 'why': f'{line["verdict"].get("why")} {no_line}'}
                changes.append({'step': 'removed', 'before': line['narration'], 'after': '', 'why': f'{reason} {no_line}'})
            else:
                old = line['narration']
                line.update(narration=new['narration'], on_screen_text=new['on_screen_text'] or line['on_screen_text'])
                changes.append({'step': 'rewritten', 'before': old, 'after': line['narration'], 'why': reason})
                spelled(line, meanings, question)   # the rewrite may bring a short form back
                before = [x['narration'] for x in lines[:lines.index(line)] if x['status'] in ('kept', 'rewritten')]
                previous = before[-1] if before else opening
                line['verdict'] = judge(judge_llm, line, by_n[line['slot']], question, previous, meanings)
                line['status'] = 'rewritten' if line['verdict']['label'] in KEPT else 'dropped'
                if line['status'] == 'dropped':
                    line['verdict']['plain'] = why_failed(line['verdict'])
                    changes.append({'step': 'removed', 'before': line['narration'], 'after': '',
                                    'why': 'The rewrite failed the check too. ' + why_failed(line['verdict'])})
            progress({'step': 'checked', 'part': 'line', 'line': line})

    kept = [line for line in lines if line['status'] in ('kept', 'rewritten')]
    previous = kept[-1]['narration'] if kept else opening
    record['closing'] = {'sentence': closing, 'label': 'NO_CLAIM', 'why': 'Fixed words written by code.', 'decided_by': 'code'}
    progress({'step': 'checked', 'part': 'closing', 'result': record['closing']})

    scenes, sources = [], []
    if record['opening']['label'] in KEPT:
        scenes.append({'narration': opening, 'on_screen_text': '', 'visual': '', 'medical': False})
    for line in kept:
        slot = by_n[line['slot']]
        problem = screen_problem(line, slot)
        line['screen_check'] = problem or 'ok'
        scenes.append({'narration': line['narration'], 'on_screen_text': '' if problem else line['on_screen_text'],
                       'visual': line['visual'], 'medical': line['verdict']['label'] == 'SUPPORTED'})
        sources.append({'scene': len(scenes), 'line': line['narration'], 'statement': slot['statement'], 'kind': slot['kind'],
                        'grade': slot['grade'], 'source': slot['source']})
    if record['closing']['label'] in KEPT:
        scenes.append({'narration': closing, 'on_screen_text': '', 'visual': '', 'medical': False})

    prompt = build_prompt(question, scenes)
    record.update(lines=lines, scenes=scenes, sources=sources, video_prompt=prompt,
                  why_no_prompt=None if prompt else 'No checked medical line is left to say.',
                  tokens={'writer': (used(writer) or 0) - spent[0], 'judge': (used(judge_llm) or 0) - spent[1]},
                  seconds=round(time.perf_counter() - started, 1), status='done')
    progress({'step': 'done', 'record': record})
    return record


def save(record, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf-8')


# ---- both parts from one question ----------------------------------------------------------------------------------------------

CACHE = 'question_to_video/runs/part2-model-calls'
RUNS = 'question_to_video/runs/part2'


class Pipeline:
    """Part 1 (live on GraphDB) and part 2 (live on Groq) for any question. Loads the name index and the meaning look-up once."""

    def __init__(self, writer=None, judge_llm=None, writer_model=None):
        from pathlib import Path
        from . import graph_facts as gf
        os.environ.pop('SSLKEYLOGFILE', None)  # Norton sets it, and Python's HTTPS then crashes (dev-machine note)
        try:
            import truststore  # Norton's HTTPS scanning needs the system certificates
            truststore.inject_into_ssl()
        except ImportError:
            pass
        if 'GROQ_API_KEY' not in os.environ:
            from dotenv import load_dotenv
            load_dotenv(Path('GAAPO/.env'), override=False)
        self.gf = gf
        self.names = gf.load_names()
        self.similar = gf.MeaningLookup(self.names)
        self.lay = gf.load_lay_names(self.names)
        self.labels, self.total = gf.labels_of(gf.CLAIM_TYPES), gf.claim_total()
        self.meanings = graph_abbreviations()
        self.writer_model = writer_model or WRITER_MODEL
        if self.writer_model == JUDGE_MODEL:
            raise ValueError('The writer must be a different model from the judge: a model never judges its own lines.')
        retry = {'reasoning_effort': 'low'} if 'gpt-oss' in self.writer_model else None  # an empty answer: once more, thinking less
        self.writer = writer or DiskCache(GroqModel(self.writer_model, retry_empty=retry), Path(CACHE + '-writer.jsonl'))
        self.judge = judge_llm or DiskCache(GroqModel(JUDGE_MODEL), Path(CACHE + '-judge.jsonl'))

    def ask(self, question, progress=lambda event: None, confirmed=None):
        """confirmed: None for a new question; else the guessed concepts the patient picked when asked back ([] = none).

        First of all (DRAFT, 21 Nov 2026): a question that touches an official 112 red flag gets the fixed 112 banner at
        once, before any look-up or model call. If it describes the person's own symptom now, nothing else follows: no
        video is made for it."""
        progress({'step': 'graph'})
        flags = self.gf.red_flags(question, self.gf.find_concepts(question, self.names, self.similar, self.lay))
        now = bool(flags) and self.gf.describes_now(question)
        if flags:
            progress({'step': 'emergency', **self.gf.emergency_banner(flags, now)})
        if now:
            record = {'question': question, 'status': 'emergency', 'red_flags': [f['id'] for f in flags],
                      'why': 'The question describes a red-flag symptom the person has now: the page shows the 112 banner '
                             'and no video is made.'}
            progress({'step': 'done', 'record': record})
            return record
        part1 = self.gf.run(question, self.names, self.similar, labels=self.labels, total=self.total, lay=self.lay,
                            confirmed=confirmed)
        if part1.get('status') == 'ask_back':   # nothing is written until the patient says which concept they meant
            record = {'question': question, 'part1': part1, 'status': 'ask_back', 'candidates': part1['candidates'],
                      'red_flags': [f['id'] for f in flags]}
            progress({'step': 'ask_back', 'candidates': part1['candidates'], 'concepts': part1['concepts']})
            progress({'step': 'done', 'record': record})
            return record
        # the patient's line in the video, the writer and the judge all get the question with the confirmed name in place of
        # a typo or joined word ("what is heartfailure" -> "what is heart failure"); the typed question is kept too
        said = self.gf.as_named(question, part1.get('concepts', []))
        record = run(said, part1, self.writer, self.judge, progress, self.meanings)
        record.update(models={'writer': self.writer_model, 'judge': JUDGE_MODEL}, confirmed=confirmed, typed=question,
                      red_flags=[f['id'] for f in flags])
        return record


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('question')
    parser.add_argument('--name', default='question')
    parser.add_argument('--writer-model', default=WRITER_MODEL, help=f'Groq model that writes (default {WRITER_MODEL}); never the judge model')
    parser.add_argument('--confirm', nargs='*', help='The guessed concepts (CUIs) you meant, when the run asked back; '
                                                     'give the flag with none for "none of these"')
    args = parser.parse_args()
    show = lambda event: print(event['step'], event.get('part', ''), (event.get('line') or {}).get('status', ''), flush=True)
    record = Pipeline(writer_model=args.writer_model).ask(args.question, show, args.confirm)
    if record['status'] == 'emergency':
        print('112: ' + record['why'])
        return
    if record['status'] == 'ask_back':
        for c in record['candidates']:
            print(f'  did you mean {c["name"]} ({c["cui"]})? you wrote "{c["words"]}", found by {c["method"]}')
        print('Run again with --confirm <CUI> ... (or --confirm alone for none of these).')
        return
    save(record, Path(RUNS, f'{args.name}.json'))
    print(json.dumps({k: record.get(k) for k in ('status', 'tokens', 'seconds')}))
    print(record.get('video_prompt') or record.get('why_no_prompt') or record.get('why'))


if __name__ == '__main__':
    main()
