# Note review of MIMIC END labels

Checks derived END events (NIHSS-based) against MIMIC-III clinical notes. Steps 2 and 4 are LLM reviews run by hand.

```
1. extract_end_notes.py -o OUT          notes of all END stays  -> OUT/<case>/{notes.txt,end_events.csv}
2. chunk_end_notes.py -d OUT            ~100k-char chunks, blind to END times
   first read: local Qwen, first_read_prompt.txt per chunk ({CHUNK_PATH})
                                          -> OUT/qwen_reviews/<case>__chunk_NN.txt
3. aggregate_end_reviews.py -d OUT      case verdicts, verbatim quote check, ±2 d excerpts
                                          -> OUT/deterioration_log.csv, OUT/<case>/excerpt_around_end.txt
4. second read: Claude on excerpts of non-YES cases, second_read_prompt.txt per group ({GROUP})
                                          -> OUT/second_read/<case>.txt
5. merge_end_reviews.py -d OUT          final verdict per case -> OUT/deterioration_log_final.csv
```

Run each script from this directory, because the scripts import each other as siblings.

The final log is used by `../relabel_mimic_end.py`, which is called from `../run_note_verified_sensitivity.sh`.

OUT = `/mnt/data1/klug/output/opsum/short_term_outcomes/end_with_imaging/end_note_verification`
