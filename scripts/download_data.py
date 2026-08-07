from datasets import load_dataset
import pandas as pd
from paths import DATA

data = load_dataset("epfml/FineWeb2-HQ", "rus_Cyrl", split="train", streaming=True)

files = {'eval_ru' : [], 'tok' : [], 'phaseA' : [], 'phaseB': []}

for i, el in enumerate(data):
    if i >= 2_000: break #put 500_000
    if i % 25 == 0:
        print(i, flush=True)
    r = i % 100
    text = el['text']
    if r == 0:  files['eval_ru'].append(text)
    elif r <= 40: files['tok'].append(text)
    elif r <= 45: files['phaseA'].append(text)
    else: files['phaseB'].append(text)

with open(DATA / 'tok.txt', 'w', encoding='utf-8') as f:
    for t in files['tok']: 
        t = ' '.join(t.split())
        if t:
            f.write(t + '\n')

for name in ['eval_ru', 'phaseA', 'phaseB']:
    pd.DataFrame({'text': files[name]}).to_parquet(DATA / f'{name}.parquet', index=False)
    print(name, len(files[name]))

    