"""Does this setup reproduce the laptop? For the demo page's three example questions, the graph step must give the same
10 facts, in the same order, and the same counts as on 1 Dec 2026 (expected_facts.json). It runs the graph step exactly
as the demo page does (names, meaning look-up, everyday names), with no writer or judge model: no tokens.

    docker compose -f docker/docker-compose.yml exec app python docker/check_reproduce.py

Prints SAME or DIFFERENT for each question and exits 1 if anything differs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from question_to_video import graph_facts as gf  # noqa: E402

expected = json.loads(Path(__file__).with_name('expected_facts.json').read_text(encoding='utf-8'))
names = gf.load_names()
similar, lay = gf.MeaningLookup(names), gf.load_lay_names(names)
labels, total = gf.labels_of(gf.CLAIM_TYPES), gf.claim_total()
print(f'GraphDB: {gf.ENDPOINT}')
print(f'Expected: {expected["made"]}\n')
same_all = True
for item in expected['questions']:
    record = gf.run(item['question'], names, similar, labels=labels, total=total, lay=lay, confirmed=None)
    facts = [f['fact'].rsplit('/', 1)[-1] for f in record.get('facts', [])]
    same = facts == item['facts'] and record.get('funnel') == item['funnel']
    same_all &= same
    print(f'{"SAME" if same else "DIFFERENT":<9} {item["question"]}')
    print(f'          funnel {record.get("funnel")}')
    if not same:
        print(f'          expected {item["funnel"]}')
        print(f'          facts    {facts}')
        print(f'          expected {item["facts"]}')
print('\nAll three questions reproduce.' if same_all else '\nSomething differs: see above.')
sys.exit(0 if same_all else 1)
