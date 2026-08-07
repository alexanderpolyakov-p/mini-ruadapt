# ruadapt-mini

Russian language adaptation of SmolLM2-135M following the [Ruadapt](https://arxiv.org/abs/2412.21140)
methodology: vocabulary extension → embedding initialization → continued pretraining.

Educational implementation — the whole pipeline is written from scratch, including LoRA.

## Result

| | fertility (tokens/word) | chars/token |
|---|---|---|
| SmolLM2-135M | 5.47 | 1.34 |
| + 8k Russian tokens | **2.62** | **2.81** |

Russian text is tokenized 2.1× more efficiently.

## How it works

The SmolLM2 tokenizer is English-centric and splits Russian words into raw bytes:
`Правительство приняло постановление` takes 50 tokens, versus 12 with a Russian
unigram vocabulary. We add 8000 Russian tokens, initialize their embeddings as the
mean of the original sub-tokens, and continue pretraining in two phases.

## Pipeline

```
download_data.py        FineWeb2-HQ (rus_Cyrl) → slices: tok / phaseA / phaseB / eval
train_tokenizer.py      SentencePiece Unigram, 16k
add_tokens.py           select 8000 candidates by (N-1)·p
extend_model.py         add_tokens → resize → mean-init of new embeddings
pack_tokenized_data.py  texts → flat uint16 binary for training
train_embd.py           phase A: body frozen, embeddings trained
train_lora.py           phase B: LoRA on the body + full-rank embeddings
```

Each script reads files from disk and writes files to disk — stages are independent.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt
for s in download_data train_tokenizer add_tokens extend_model \
         pack_tokenized_data train_embd train_lora; do
    python scripts/$s.py
done
```

Paths can be overridden via `RUADAPT_DATA` and `RUADAPT_ART`.
Steps 1–5 run on CPU/MPS; training needs a GPU.

## Simplifications

Vocabulary extension instead of replacement; `add_tokens` instead of merging into BPE;
mean initialization instead of FOCUS; no instruction-tuning phase (LEP).

## References

- [Tikhomirov & Chernyshev, LEP (2024)](https://arxiv.org/abs/2412.21140)
- [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ)
