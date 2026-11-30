"""Split each case's notes.txt into chunks that fit the local LLM context.

Chunks are blind to the pipeline's END events to avoid biasing the reviewer.
Output: <notes_dir>/<case>/chunks/chunk_<NN>.txt
"""
import argparse
import glob
import os
import re

MAX_CHUNK_CHARS = 100_000  # ~25k tokens, leaves room in a 64k context
NOTE_HEADER = re.compile(r'^(={100}\n.*\n={100}\n)', flags=re.M)


def split_notes(text: str) -> list:
    # Re-attach each header to its note body
    parts = NOTE_HEADER.split(text)
    return [h + b for h, b in zip(parts[1::2], parts[2::2])]


def pack(notes: list) -> list:
    # Greedy packing of whole notes, chronological order preserved
    chunks, current = [], ''
    for note in notes:
        if current and len(current) + len(note) > MAX_CHUNK_CHARS:
            chunks.append(current)
            current = ''
        current += note
    return chunks + [current] if current else chunks


def main(notes_dir: str) -> None:
    for case_dir in sorted(glob.glob(os.path.join(notes_dir, '*_*/'))):
        chunks = pack(split_notes(open(os.path.join(case_dir, 'notes.txt')).read()))

        out_dir = os.path.join(case_dir, 'chunks')
        os.makedirs(out_dir, exist_ok=True)
        for i, chunk in enumerate(chunks, start=1):
            header = f'CASE {os.path.basename(case_dir.rstrip("/"))} | chunk {i}/{len(chunks)}\n\n'
            with open(os.path.join(out_dir, f'chunk_{i:02d}.txt'), 'w') as f:
                f.write(header + chunk)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--notes_dir', required=True)
    main(parser.parse_args().notes_dir)
