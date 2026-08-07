import pyarrow.parquet as pq
from paths import DATA
import json 
from pathlib import Path
import torch
import torch.nn.functional as F
from typing import Tuple
import numpy as np

def measure_tokenizer(name, tokenizer, n_docs=1000, char_limit=2000):

    texts = pq.read_table(DATA / 'eval_ru.parquet', columns=['text']).column('text').to_pylist()
    texts = [t[:char_limit] for t in texts[:n_docs]]           

    tot_tokens = tot_words = tot_chars = 0

    for el in texts:
        ids = tokenizer(el, add_special_tokens=False).input_ids   
        tot_tokens += len(ids)
        tot_words  += len(el.split())                 
        tot_chars  += len(el)                            

    return {
        "experiment": name,
        "eval_file": "eval_ru.parquet",
        "n_docs": len(texts),
        "char_limit": n_docs,
        "fertility": round(tot_tokens / tot_words, 4),
        "chars_per_token": round(tot_chars / tot_tokens, 4),
        "tot_tokens": tot_tokens,
        "tot_words": tot_words,
        "tot_chars": tot_chars,
    }

def save_json_result(metric, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)  
    with open(path, 'w', encoding = 'utf-8') as f:
        json.dump(metric, f, ensure_ascii=False, indent = 2)

def get_batch(data, batch_size, block, device) -> Tuple[torch.tensor]:

    starts = np.random.randint(0, len(data) - block - 1, batch_size)

    X = torch.empty((batch_size, block), dtype = torch.long, device=device)
    Y = torch.empty((batch_size, block), dtype = torch.long, device=device)

    for i in range(batch_size):
        s = starts[i]
        X[i] = torch.from_numpy(data[s: s + block].astype(np.int64))
        Y[i] = torch.from_numpy(data[s + 1 : s + block + 1].astype(np.int64))

    return X, Y

@torch.no_grad()
def evaluate(model, data, batch_size, block, device, n_batches=10):
    model.eval()
    tot = 0.0
    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, block, device)
        out = model(x)
        tot += F.cross_entropy(
            out.logits.view(-1, out.logits.size(-1)), y.view(-1)
        ).item()
    model.train()
    return tot / n_batches