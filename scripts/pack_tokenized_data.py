import pyarrow.parquet as pq
from paths import DATA, ART 
from transformers import AutoTokenizer
import numpy as np
from pathlib import Path
from utils import save_json_result

phaseA_data = DATA / 'phaseA.parquet'
phaseB_data = DATA / 'phaseB.parquet'
tokenizer = AutoTokenizer.from_pretrained(ART / 'extended')

assert len(tokenizer) < 65536, f"vocab {len(tokenizer)} не влезает в uint16"

def write_bin_tokenization(file_name, tokenizer):

    read_file_name = Path(file_name)
    write_file_name = read_file_name.with_suffix('.bin')

    pf = pq.ParquetFile(file_name)

    N_tok = 0

    with open(write_file_name, 'wb') as f:
        #прочитать с диска
        for batch in pf.iter_batches(batch_size = 1000, columns = ['text']):
            b = batch.column('text').to_pylist()
            result = []
            tokens_ids = tokenizer(b, add_special_tokens = False)['input_ids']
            for el in tokens_ids:
                result.extend(el)
                result.append(tokenizer.eos_token_id)

            N_tok += len(result)
            np.array(result, dtype=np.uint16).tofile(f)

    arr = np.memmap(write_file_name, dtype = np.uint16, mode = 'r')
    print(len(arr), "токенов")
    print(arr.max(), "макс id, словарь:", len(tokenizer))
    print(tokenizer.decode(arr[:50].astype(np.int64)))

    return N_tok

if __name__ == '__main__':
    n_a = write_bin_tokenization(phaseA_data, tokenizer)
    n_b = write_bin_tokenization(phaseB_data, tokenizer)

    metadata = {
        "dtype": "uint16",
        "vocab_size": len(tokenizer),
        "tokenizer": "artifacts/extended",
        "eos_token_id": tokenizer.eos_token_id,
        "n_tokens": {"phaseA.bin": n_a, "phaseB.bin": n_b},
        }

    save_json_result(metadata, DATA / 'meta.json')