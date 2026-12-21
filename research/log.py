"""Append a timestamped entry to EXPERIMENT_LOG.md:  python log.py ID "title" "hypothesis" "configuration" "result" "conclusion" """
import sys, datetime
from pathlib import Path
i, title, *rest = sys.argv[1:]
f = Path(__file__).with_name('EXPERIMENT_LOG.md')
head = '' if f.exists() else '# Experiment log\n\nTimes are local (EST) and mark when the result was recorded. Entries are in the order the work was done. All metrics are in `results/experiments.csv`.\n'
with f.open('a', encoding='utf8') as h:
    h.write(head + f'\n## {i}: {title}\n*{datetime.datetime.now():%Y-%m-%d %H:%M}*\n\n' + ''.join(f'- **{k}:** {v}\n' for k, v in zip(['Hypothesis', 'Configuration', 'Result', 'Conclusion'], rest)))
