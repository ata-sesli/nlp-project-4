"""3-round LLM-as-judge pipeline for COE025 Project 4 (Uzbek <-> Turkish).

Steps (each is a script in this folder):
  0. flores.py         - FLORES-200 dev/devtest (public download) into local TSV files
  1. freeze_items.py   - pick the judged items with a fixed seed BEFORE anyone looks at outputs
  2. make_pairs.py     - build A/B pairs; the A/B answer key goes to a sealed file
  3. probes.py         - (optional) known-answer test pairs on FLORES dev
  4. run_judge.py      - rounds 1-3 with any provider (gemini = free Google AI Studio key; groq, cerebras,
                         mistral for the council; anthropic, jev, mock)
  5. unseal_and_score.py - only after every judgment is saved: unseal, combine rounds, report
  6. human_sheet.py    - blind voting sheet for each human reviewer, and reading it back
  7. agreement.py      - Cohen's kappa and coverage per direction (human-judge, human-human, judge-judge)
"""
