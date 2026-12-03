"""What in the page facts is not a guideline statement, shared by the graph build (build_kg.py) and search (evidence_store.py).
Counted 2026-11-11 of 43,466 guideline facts: 251 reference titles, 243 author-disclosure rows, 646 sentences cut off halfway,
and an interview study of patients and carers (214 facts) filed among the guidelines. In the search test 4 key points were found
only through them ("sit or lie down" from a carer's quote). 15 random examples of each were read. Moved here from
evidence_store.py on 2026-11-12, so the graph leaves them out too, not only search. paper_titles (2026-11-15) needs the page
transcriptions, so only the graph v2 build uses it; the older graphs stay as they were compared."""
import re

NOT_GUIDELINES = ('pattenden-2005-',)  # an interview study of patients and carers, filed among the guidelines
CITATION = re.compile(r'\b(?:et al\b|doi\b|DOI\b|PMID|J Am Coll Cardiol|Eur Heart J|Eur J Heart Fail|N Engl J Med|Lancet\b|Circulation\b|'
                      r'JAMA\b|BMJ\b|Heart Rhythm\b|Europace\b|Expert Witness:|Employment:)|\b(?:19|20)\d{2}\s*;\s*\d+|'
                      r'^(?:[A-Z][\w\'\-]+ [A-Z]{1,3}[,.]\s*){2,}|'
                      r':[^:]{3,}\b(?i:study|trial|analysis|meta-analysis|review|cohort|registry|statement|update|guidelines?|report|survey|'
                      r'experience)\.?$')
QUOTE = re.compile(r'\((?:carer|patient|participant|interviewee|husband|wife|son|daughter|relative)\s*\d+\b|^[“"‘].*[”"’]\s*(?:\(.{0,60}\))?\.?$',
                   re.I)
CUT_OFF = re.compile(r'\b(?:to|of|and|or|the|a|an|with|for|in|on|by|from|that|which|than|as|at|is|are|be|was|were|such|including|e\.g\.)$')
# A paper title (2026-11-15): the page-facts build split each reference into author list, title and journal and dropped only the
# author and journal pieces, so 454 bare titles reached graph v2 (26 reference pages, 14 guidelines; 20 random ones read, all titles).
# A fact is a title when its line in the page's transcription is a full reference: an author list first, then a journal year and
# volume or a doi.
PARTICLE = r"(?:(?:van|von|de|der|den|del|della|di|da|du|le|la|el|al|dos|das|ten|ter)\s+)*"
AUTHOR = PARTICLE + r"[A-Z][\w'’\-]+(?:\s[A-Z][a-z][\w'’\-]+)?,?\s(?:[A-Z]{1,3}(?:-[A-Z]{1,2})?|[A-Z]\.(?:\s?-?[A-Z]\.)*)"
REFERENCE_START = re.compile(rf"^\s*(?:\[?\d{{1,4}}[\].]?\s*)?{AUTHOR}[,.;]")  # "722. Ponikowski P," or "Kim, C.,"
REFERENCE_SOURCE = re.compile(r"\b(?:19|20)\d{2}\s*[;,]\s*\d+\s*(?:\(\s*\S+\s*\))?\s*[:,]\s*[eE]?\d+|\bdoi\b|doi\.org|"
                              r"\(\s*(?:19|20)\d{2}[a-z]?\s*\)\.")  # "2015;36:657", a doi, or "(2019)."


def rubbish(text):
    """Why a fact is not a guideline statement, or None. Lower case only for a cut-off word, because "; I; A" at the end is a
    class and level, and a dose-table row may end in "n/a"."""
    text = re.sub(r'\s+', ' ', text).strip()
    if CITATION.search(text):
        return 'reference title'
    if QUOTE.search(text):
        return 'interview quote'
    if text.endswith(',') or (CUT_OFF.search(text.rstrip(' ,;:')) and not text.endswith('n/a')):
        return 'cut off'
    return None


def left_out(fact):
    """Why a fact row (document, text) stays out of the graph and search, or None."""
    if fact['document'].startswith(NOT_GUIDELINES):
        return 'interview study'
    return rubbish(fact['text'])


def reference_entry(line):
    """Is this line of a page a full literature reference?"""
    line = re.sub(r'[*_`$\\]', '', line)  # markdown marks, as in "*Eur Heart J* 2015;**36**:657"
    return bool(REFERENCE_START.match(line) and REFERENCE_SOURCE.search(line))


def letters(text):
    return ''.join(c for c in text.lower() if c.isalnum())


def paper_titles(facts, page_text, shortest=20):
    """The ids of the facts that sit inside a full reference on their page (graph v2 only, 2026-11-15). page_text(document, page)
    gives the page's transcription or None. A fact not from a page, not found on it (a table row is written differently there) or
    shorter than `shortest` letters stays."""
    out, lines = set(), {}
    for f in facts:
        if f.get('source', 'page') != 'page':
            continue
        key = (f['document'], f['page'])
        if key not in lines:
            text = page_text(*key)
            lines[key] = [(letters(line), line) for line in text.splitlines()] if text else []
        probe = letters(f['text'])[:60]
        if len(probe) >= shortest and any(probe in plain and reference_entry(line) for plain, line in lines[key]):
            out.add(f['fact_id'])
    return out
