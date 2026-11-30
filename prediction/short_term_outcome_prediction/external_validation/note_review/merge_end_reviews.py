"""Merge Qwen full-stay reviews with Claude second reads (±2 days around END) into the final log.

final_verdict:
    YES                       Qwen YES with ≥1 verbatim-verified quote, or Claude YES
    NO / UNCLEAR              Claude second-read verdict otherwise
    NOT_DOCUMENTED            Claude NO but no clinical (non-imaging/ECG/echo) note in the END window
"""
import argparse
import os

import pandas as pd

from aggregate_end_reviews import EXCERPT_WINDOW, normalise, note_time, parse_review
from chunk_end_notes import split_notes

NON_CLINICAL_CATEGORIES = {'Radiology', 'ECG', 'Echo'}


def count_clinical_notes(case_dir: str, end_times: pd.Series) -> tuple:
    # Clinical notes in the whole stay and within ±EXCERPT_WINDOW of any END event
    notes = split_notes(open(os.path.join(case_dir, 'notes.txt')).read())
    in_stay, in_window = 0, 0
    for note in notes:
        header = note.split('\n')[1]
        if header.split(' | ')[1].strip() in NON_CLINICAL_CATEGORIES:
            continue

        in_stay += 1
        if any(abs(note_time(header) - t) <= EXCERPT_WINDOW for t in end_times):
            in_window += 1

    return in_stay, in_window


def final_verdict(row: pd.Series) -> str:
    if row.qwen_verdict == 'YES' and row.n_quotes_verified > 0:
        return 'YES'

    if row.claude_verdict == 'NO' and row.n_clinical_notes_window == 0:
        return 'NOT_DOCUMENTED'

    return row.claude_verdict


def main(notes_dir: str) -> None:
    log = pd.read_csv(os.path.join(notes_dir, 'deterioration_log.csv'))

    rows = []
    for row in log.itertuples():
        case_dir = os.path.join(notes_dir, row.case_admission_id)
        end_times = pd.to_datetime(pd.read_csv(os.path.join(case_dir, 'end_events.csv')).sample_date)
        in_stay, in_window = count_clinical_notes(case_dir, end_times)

        claude = {'claude_verdict': None, 'claude_quotes_verified': None, 'claude_evidence': None, 'claude_comment': None}
        review_path = os.path.join(notes_dir, 'second_read', f'{row.case_admission_id}.txt')
        if os.path.exists(review_path):
            verdict, evidence = parse_review(review_path)
            notes_text = normalise(open(os.path.join(case_dir, 'notes.txt')).read())
            verified = [e for e in evidence if normalise(e['quote']) in notes_text]
            comment = [l for l in open(review_path).read().splitlines() if l.startswith('COMMENT:')]
            claude = {
                'claude_verdict': verdict,
                'claude_quotes_verified': f'{len(verified)}/{len(evidence)}',
                'claude_evidence': ' || '.join(f"{e['time'].strip()} [{e['row_id']}] {e['quote']}" for e in evidence),
                'claude_comment': comment[0].removeprefix('COMMENT:').strip() if comment else None,
            }

        rows.append({'n_clinical_notes_stay': in_stay, 'n_clinical_notes_window': in_window, **claude})

    log = pd.concat([log, pd.DataFrame(rows)], axis=1)
    log['final_verdict'] = log.apply(final_verdict, axis=1)
    log.to_csv(os.path.join(notes_dir, 'deterioration_log_final.csv'), index=False)
    print(log.final_verdict.value_counts().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--notes_dir', required=True)
    main(parser.parse_args().notes_dir)
