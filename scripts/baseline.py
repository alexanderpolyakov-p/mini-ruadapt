from transformers import AutoTokenizer
from paths import RESULTS
from utils import measure_tokenizer, save_json_result

name = 'HuggingFaceTB/SmolLM2-135M'
tokenizer = AutoTokenizer.from_pretrained(name)     
metric = measure_tokenizer('baseline', tokenizer=tokenizer)
save_json_result(metric, RESULTS / 'baseline.json')