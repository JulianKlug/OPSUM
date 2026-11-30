"""Extract all MIMIC-III notes of hospital stays with an END event, for manual verification.

Output layout:
    <out>/index.csv                        one row per END case
    <out>/<hadm_id>_<icustay_id>/
        end_events.csv                     END events detected by the pipeline
        notes.txt                          all notes of the stay, chronological
"""
import argparse
import os

import pandas as pd

MIMIC_DIR = '/mnt/hdd1/datasets/mimiciii_1.4'
END_OUTCOMES_PATH = (
    '/mnt/data1/klug/datasets/opsum/short_term_outcomes/with_imaging/mimic_prepro_16022026_095909/'
    'preprocessed_outcomes_short_term_16022026_095909.csv'
)
END_LABEL = 'early_neurological_deterioration'
NOTE_CHUNK_SIZE = 200_000
NOTE_SEPARATOR = '=' * 100


def load_end_events(path: str) -> pd.DataFrame:
    # case_admission_id = "<hadm_id>_<icustay_id>"
    df = pd.read_csv(path)
    df = df[df.outcome_label == END_LABEL].copy()
    df[['hadm_id', 'icustay_id']] = df.case_admission_id.str.split('_', expand=True).astype(int)
    return df


def load_notes(hadm_ids: set) -> pd.DataFrame:
    # Stream NOTEEVENTS (~4 GB uncompressed), keep only notes of target stays
    path = os.path.join(MIMIC_DIR, 'NOTEEVENTS.csv.gz')
    kept = []
    for chunk in pd.read_csv(path, chunksize=NOTE_CHUNK_SIZE, low_memory=False):
        kept.append(chunk[chunk.HADM_ID.isin(hadm_ids)])

    notes = pd.concat(kept)

    # Notes without CHARTTIME (e.g. discharge summaries) fall back to CHARTDATE
    notes['sort_time'] = pd.to_datetime(notes.CHARTTIME).fillna(pd.to_datetime(notes.CHARTDATE))
    return notes.sort_values(['HADM_ID', 'sort_time', 'ROW_ID'])


def format_note(note: pd.Series) -> str:
    time = note.CHARTTIME if pd.notna(note.CHARTTIME) else f'{note.CHARTDATE} (date only)'
    error_flag = '  [ISERROR]' if note.ISERROR == 1 else ''
    header = f'{NOTE_SEPARATOR}\n{time} | {note.CATEGORY} | {note.DESCRIPTION} | ROW_ID {note.ROW_ID}{error_flag}\n{NOTE_SEPARATOR}'
    return f'{header}\n{note.TEXT.strip()}\n'


def main(output_dir: str) -> None:
    end_df = load_end_events(END_OUTCOMES_PATH)
    notes = load_notes(set(end_df.hadm_id))

    index_rows = []
    for case_id, events in end_df.groupby('case_admission_id'):
        hadm_id = events.hadm_id.iloc[0]
        case_dir = os.path.join(output_dir, case_id)
        os.makedirs(case_dir, exist_ok=True)

        events.to_csv(os.path.join(case_dir, 'end_events.csv'), index=False)

        case_notes = notes[notes.HADM_ID == hadm_id]
        with open(os.path.join(case_dir, 'notes.txt'), 'w') as f:
            f.write('\n'.join(format_note(n) for _, n in case_notes.iterrows()))

        index_rows.append({
            'case_admission_id': case_id,
            'subject_id': case_notes.SUBJECT_ID.iloc[0] if len(case_notes) else None,
            'hadm_id': hadm_id,
            'icustay_id': events.icustay_id.iloc[0],
            'n_end_events': len(events),
            'first_end_time': events.sample_date.min(),
            'n_notes': len(case_notes),
        })

    pd.DataFrame(index_rows).to_csv(os.path.join(output_dir, 'index.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output_dir', required=True)
    main(parser.parse_args().output_dir)
