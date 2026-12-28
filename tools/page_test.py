"""Opens the page in a real browser and checks what visitors see: the exercise, the label scores and one feature edit.

Run: python tools/page_test.py            (pip install playwright, then: playwright install chromium)
     BROWSER=chrome python tools/page_test.py    uses the Chrome already on this computer
"""
import functools
import http.server
import os
import re
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).parent.parent / 'docs'
# What each label should turn out to be, and a sentence that breaks it if it is wrong. Written out here on purpose, not read
# from the page's code, so that a fault in that code cannot hide itself.
LABELS = {
    'After “In the park the”, it fires when the word is an animal or a person.': (True, None, 'cat'),
    'After “Outside the”, it fires for food, vehicles, clothes and other things.': (True, None, 'cat'),
    'After “One day the”, it fires when the word is an animal.': (False, None, 'woman'),
    'After “Soon the”, it fires when the word is an animal or a person.': (False, None, 'bus'),
    'It fires when the opening contains “said”.': (True, 'The', 'cat'),
    'It fires when the first word is “In”.': (True, 'The', 'cat'),
    'It fires when the first word is “The”.': (False, 'And the', 'cat'),
    'It fires when the opening contains “saw”.': (False, 'Near the pond the', 'cat'),
}
# Label scores on new nouns, then on new nouns and openings: first the feature, then the best raw number.
SCORES = [
    ['Animals', '#27', '83%', '67%', 'number 13', '87%', '94%'],
    ['Food', '#111', '74%', '58%, failed', 'number 33', '66%', '76%'],
    ['Vehicles', '#5', '62%', '50%, failed', 'number 50', '66%', '63%'],
    ['Clothes', '#121', '79%', '61%', 'low number 27', '73%', '67%'],
]
failed = 0


def check(name, ok, seen=''):
    global failed
    failed += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{'' if ok else f': {seen}'}", flush=True)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def play(page, honest):
    """Judges all eight labels. An honest player gives the right verdict, the other always says that the label holds."""
    text = lambda selector: page.locator(selector).first.inner_text()
    page.click('#trial [data-start]')
    page.wait_for_selector('.claim + p', timeout=60000)
    met = set()
    for _ in LABELS:
        claim = text('.claim + p')
        holds, opening, word = LABELS[claim]
        met.add(claim)
        if opening:
            page.select_option('#trial [data-opening]', opening)
        page.click(f'#trial [data-word="{word}"]')
        result = text('.tried .proof b')
        page.click(f'[data-verdict="{"holds" if holds or not honest else "wrong"}"]')
        answer = text('#trial [aria-live] h4')
        expected = f"{'You are right' if honest or holds else 'Not this time'}: the label {'holds' if holds else 'is wrong'}"
        if honest:
            check(f'{claim} The test shows it', result == ('fits the label' if holds else 'breaks the label'), result)
        check(f'{claim} {expected}', answer == expected, answer)
        page.click('#trial [data-next]')
    check('all eight labels came up', len(met) == 8, len(met))
    return text('#trial')


server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Quiet, directory=DOCS))
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as p:
    browser = p.chromium.launch(channel=os.environ.get('BROWSER'))
    page = browser.new_page(viewport={'width': 1300, 'height': 900}, reduced_motion='reduce')
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(f'http://127.0.0.1:{server.server_port}/#text=Mia+saw+that+the+fox+was')
    page.wait_for_selector('#labelTable table', timeout=120000)

    print('Label scores')
    rows = [re.split(r'\s*\t\s*', r.strip()) for r in page.locator('#labelTable tr').all_inner_texts()[2:]]
    for row, expected in zip(rows, SCORES, strict=True):
        check(expected[0], row == expected, row)

    print('Prove this label wrong')
    end = play(page, honest=True)
    check('a careful player gets 8 of 8', 'You judged 8 of 8 labels correctly' in end and 'exposed 4 of 4 wrong labels' in end, end[:200])
    check('one label survives new sentences', 'Only 1 of 4 still holds' in end, end[-400:])
    end = play(page, honest=False)
    check('always saying "holds" gets 4 of 8', 'You judged 4 of 8 labels correctly' in end, end[:200])

    print('Editing a feature')
    page.locator('#surgery').scroll_into_view_if_needed()
    page.click('#surgeryFeatures [data-feature="27"]')
    page.locator('#strength').fill('0')
    page.wait_for_selector('#control .pushes', timeout=120000)
    note = page.locator('#control p').first.inner_text()
    numbers = [int(n) for n in re.findall(r'\d+', note)]
    # The last digits can differ between computers, so the counts have a little room.
    check('removing #27 for the fox moves 21%, a random push 13% and a natural one 14%', numbers[:3] == [21, 13, 14], note)
    check('it beats about 186 of 200 random and 185 of 200 natural pushes', len(numbers) == 7 and abs(numbers[3] - 186) <= 2 and abs(numbers[5] - 185) <= 2, note)
    check('no errors on the page', not errors, errors)
    browser.close()
print('FAILED' if failed else 'All page checks passed')
raise SystemExit(bool(failed))
