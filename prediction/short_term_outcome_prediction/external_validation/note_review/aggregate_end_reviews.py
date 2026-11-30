"""Aggregate per-chunk Qwen reviews into one deterioration log per END case.

Per case:
    verdict          YES if any chunk YES, else UNCLEAR if any chunk UNCLEAR/MALFORMED/ERROR, else NO
    quotes_verified  share of evidence quotes found verbatim in notes.txt (hallucination check)
    min_gap_hours    smallest |evidence note time - END event time|, among verified quotes
Also writes ±EXCERPT_WINDOW notes around each END event for cases needing a second read.
"""
import argparse
import glob
import os
import re

import pandas as pd

from chunk_end_notes import split_notes

EXCERPT_WINDOW = pd.Timedelta(days=2)
VERDICT_PRIORITY = ['YES', 'UNCLEAR', 'NO']  # case verdict = first one present
EVIDENCE_LINE = re.compile(r'^-\s*(?P<time>[^|]+)\|\s*ROW_ID\s*(?P<row_id>\d+)\s*\|\s*"?(?P<quote>.*?)"?\s*$')


def normalise(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip().lower()


def parse_review(path: str) -> tuple:
    # Returns (verdict, [(time, row_id, quote), ...]); replies without a VERDICT line count as UNCLEAR.
    # Replies with commentary before the VERDICT line (saved as MALFORMED) are still parsed.
    text = open(path).read()
    match = re.search(r'^\W*VERDICT:\W*(YES|NO|UNCLEAR)\W*$', text, flags=re.M)
    if not match:
        return 'UNCLEAR', []

    evidence = [m.groupdict() for m in map(EVIDENCE_LINE.match, text.splitlines()) if m]
    return match.group(1), evidence


def note_time(header: str) -> pd.Timestamp:
    # "2142-11-26 18:41:00 | ..." or "2142-11-26 (date only) | ..."
    return pd.to_datetime(header.split(' | ')[0].replace(' (date only)', ''))


def write_excerpt(case_dir: str, notes: list, end_times: pd.Series) -> None:
    kept = [n for n in notes if any(abs(note_time(n.split('\n')[1]) - t) <= EXCERPT_WINDOW for t in end_times)]
    with open(os.path.join(case_dir, 'excerpt_around_end.txt'), 'w') as f:
        f.write(''.join(kept))


def review_case(case_dir: str, reviews_dir: str) -> dict:
    case_id = os.path.basename(case_dir.rstrip('/'))
    review_paths = sorted(glob.glob(os.path.join(reviews_dir, f'{case_id}__chunk_*.txt')))
    n_chunks = len(glob.glob(os.path.join(case_dir, 'chunks', 'chunk_*.txt')))

    parsed = [parse_review(p) for p in review_paths]
    chunk_verdicts = {v for v, _ in parsed}
    if len(review_paths) < n_chunks:
        chunk_verdicts.add('UNCLEAR')  # missing review = not assessed
    verdict = next(v for v in VERDICT_PRIORITY if v in chunk_verdicts)

    # Verbatim check of quotes against the full notes
    notes_text = normalise(open(os.path.join(case_dir, 'notes.txt')).read())
    evidence = [e for _, ev in parsed for e in ev]
    verified = [e for e in evidence if normalise(e['quote']) in notes_text]

    # Timing of verified evidence vs END events
    end_times = pd.to_datetime(pd.read_csv(os.path.join(case_dir, 'end_events.csv')).sample_date)
    gaps = []
    for e in verified:
        t = pd.to_datetime(e['time'].strip(), errors='coerce')
        if pd.notna(t):
            gaps.append(min(abs((t - end_times).dt.total_seconds() / 3600)))

    if verdict != 'YES' or not verified:
        write_excerpt(case_dir, split_notes(open(os.path.join(case_dir, 'notes.txt')).read()), end_times)

    return {
        'case_admission_id': case_id,
        'qwen_verdict': verdict,
        'chunks_reviewed': f'{len(review_paths)}/{n_chunks}',
        'n_quotes': len(evidence),
        'n_quotes_verified': len(verified),
        'min_gap_hours': round(min(gaps), 1) if gaps else None,
        'end_times': '; '.join(str(t) for t in end_times),
        'evidence': ' || '.join(f"{e['time'].strip()} [{e['row_id']}] {e['quote']}" for e in verified),
    }


def main(notes_dir: str) -> None:
    reviews_dir = os.path.join(notes_dir, 'qwen_reviews')
    case_dirs = sorted(d for d in glob.glob(os.path.join(notes_dir, '*_*/')) if 'qwen' not in d)
    log = pd.DataFrame([review_case(d, reviews_dir) for d in case_dirs])
    log.to_csv(os.path.join(notes_dir, 'deterioration_log.csv'), index=False)
    print(log.qwen_verdict.value_counts().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--notes_dir', required=True)
    main(parser.parse_args().notes_dir)
