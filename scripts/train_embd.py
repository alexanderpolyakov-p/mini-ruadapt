from transformers import AutoModelForCausalLM, AutoTokenizer
from paths import DATA, RESULTS, ART, CHECK
import torch 
import numpy as np
from torch.optim import AdamW
import torch.nn.functional as F
from tqdm import tqdm
from collections import deque
from utils import get_batch, evaluate, save_json_result

if __name__ == '__main__':

    #скачать данные подгрузить модель
    data = np.memmap(DATA / 'phaseA.bin', mode = 'r', dtype = np.uint16)
    eval_data = np.memmap(DATA / 'phaseB.bin', mode = 'r', dtype = np.uint16)

    #device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    tokenizer = AutoTokenizer.from_pretrained(ART / 'extended')
    model = AutoModelForCausalLM.from_pretrained(ART / 'extended')
    model.to(device)

    #заморозить стлои
    for p in model.parameters():
        p.requires_grad = False

    model.get_input_embeddings().weight.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=0.0001)

    #параметры тренировки: 
    N_iter = 1000
    block = 512
    batch_size = 2

    #включить логирование
    cfg = dict(phase="A", mode="embeddings_only", lr=1e-4, n_iter=N_iter,
               block=block, batch_size=batch_size, vocab_size=len(tokenizer),
               device=device, data_tokens=len(data))
        
    window = deque(maxlen=50)
    history = []

    pbar = tqdm(range(N_iter))

    for i in pbar:
        optimizer.zero_grad()

        #достаем батчи - форма (batchsize, block)
        x, y = get_batch(data, batch_size, block, device)

        #forward pass
        #считаем аутпут модели: 
        #форма (batch, block, vocab) для каждого элемента blok - получили свою веротяность.
        out = model.forward(x) 
        logits = out.logits.view(-1, out.logits.size(-1)) 
        true_values = y.view(-1)
        loss = F.cross_entropy(logits, true_values)

        #backward pass
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()

        window.append(loss.item())
        smooth = float(np.mean(window))
        pbar.set_postfix(loss=f"{smooth:.4f}")

        rec = {
            "step": i,
            "loss": loss.item(),
            "loss_smooth": smooth,
            "grad_norm": gn.item(),
        }

        if i % 100 == 0:
            rec["eval_loss"] = evaluate(model, eval_data, batch_size, block, device)

        history.append(rec)

    model.save_pretrained(CHECK / 'phaseA')
    tokenizer.save_pretrained(CHECK / 'phaseA')
    save_json_result({"config": cfg, "history": history}, RESULTS / 'phase_a_history.json')