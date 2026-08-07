from paths import ART
from transformers import AutoTokenizer
import math
import json

#download_tok
name = 'HuggingFaceTB/SmolLM2-135M'
tokenizer = AutoTokenizer.from_pretrained(name)

#extract tokens
vocab = []
with open(ART / 'ru_tok.vocab', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        tok, score = line.strip('\n').split('\t')
        tok = tok.replace('\u2581',' ')
        vocab.append((tok, float(score)))

special_tok = [ '<unk>', '<s>', '</s>' ]
candidates = []

#extract tokens
for t, log_prob in vocab:
    if t in special_tok: continue
    out = tokenizer(t, add_special_tokens=False)
    N = len(out['input_ids'])
    if N < 2: continue
    gain = math.exp(log_prob) * (N - 1)
    candidates.append({'tok': t, 'p': math.exp(log_prob), 'N': N, 'gain': gain})

candidates = sorted(candidates, key = lambda x: x['gain'], reverse=True)

with open(ART / 'candidates.json', 'w', encoding = 'utf-8') as f:
    json.dump(candidates[:8000], f, ensure_ascii=False, indent=2)
