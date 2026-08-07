from transformers import AutoModelForCausalLM, AutoTokenizer
from paths import ART, RESULTS
import json 
import torch
from utils import measure_tokenizer, save_json_result

name = 'HuggingFaceTB/SmolLM2-135M'
tokenizer = AutoTokenizer.from_pretrained(name)     
model = AutoModelForCausalLM.from_pretrained(name)
print(model.config.tie_word_embeddings)

vocab = tokenizer.vocab
old_embedding_matrix = model.get_input_embeddings().weight.clone().detach()
print(f'initial vocab {len(vocab)}, initial embeggnd matrx {old_embedding_matrix.shape}')

#добавить новые токены в словарь
with open(ART / 'candidates.json', 'r', encoding='utf-8') as f:
    out = f.read()
    
candidates = json.loads(out)
words = [x['tok'] for x in candidates]

#посчитать среднее по старым токенам
old_embd_avg = []
for cand in candidates:
    ids = tokenizer(cand['tok'], add_special_tokens=False).input_ids
    old_embd_avg.append(old_embedding_matrix[ids].mean(dim=0))

#поменять матрицу эмбеддингов + правильно инициализировать:
res = tokenizer.add_tokens(words, special_tokens = False)
print(f'tokens added to vocab {res}')

new_vocab_length = len(tokenizer)
model.resize_token_embeddings(new_vocab_length)

with torch.no_grad():
    emb = model.get_input_embeddings().weight
    for cand, vec in zip(candidates, old_embd_avg):
        new_id = tokenizer.convert_tokens_to_ids(cand['tok'])
        emb[new_id] = vec

#сохранить получены токенизатор и модель:
OUT = ART / 'extended'
tokenizer.save_pretrained(OUT)
model.save_pretrained(OUT)

#сделать инициализированный замер: 
t2 = AutoTokenizer.from_pretrained(OUT)
metric = measure_tokenizer('after_extend', tokenizer=t2)
save_json_result(metric, RESULTS / 'after_extend.json')