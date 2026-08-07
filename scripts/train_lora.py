import torch
import numpy as np
import torch.nn as nn
from torch.optim import AdamW
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from paths import DATA, RESULTS, CHECK
from utils import save_json_result, evaluate, get_batch
from tqdm import tqdm
from collections import deque

class LoRALinear(nn.Module):
    def __init__(self, layer, r, alpha):
        super().__init__()
        self.layer = layer
        self.A = nn.Linear(in_features=layer.in_features, out_features=r, bias=False) #инициализируется сама
        self.B = nn.Linear(in_features=r, out_features=layer.out_features, bias=False)
        self.scale = alpha / r

        self.B.weight.data.fill_(0)
        
        for p in layer.parameters():
            p.requires_grad = False

    def forward(self, x):
        out = self.layer(x) + self.scale * self.B(self.A(x))
        return out

class LoRAModel(nn.Module):
    def __init__(self, model, r, alpha, targets):
        super().__init__()
        self.model = model
        self.targets = targets
        self.lora_config = {
            'r' : r,
            'alpha' : alpha,
        }

        for p in model.parameters():
            p.requires_grad = False

        #сначала выясняем к каким слоям прикрутить матрицы A и B а дальше отдельным проходом оборачиваем
        #так как каждый раз меняем исходное дерево делаем в два прохода
        to_replace = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and name.rsplit('.', 1)[-1] in self.targets:
                to_replace.append((name, module))

        # проход 2: подменить
        for name, module in to_replace:
            parent_path, attr = name.rsplit('.', 1)
            parent = model.get_submodule(parent_path)
            setattr(parent, attr, LoRALinear(module, **self.lora_config))

        self.model.get_input_embeddings().weight.requires_grad = True

    def forward(self, *a, **kw):
        return self.model(*a, **kw)

    @torch.no_grad()
    def merge(self):

        to_merge = []

        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                to_merge.append((name, module))

        for name, module in to_merge:

            parent_path, attr = name.rsplit('.', 1)
            parent = self.model.get_submodule(parent_path)

            A = module.A.weight
            B = module.B.weight

            module.layer.weight.data += module.scale * (B @ A)
            module.layer.weight.requires_grad = True

            setattr(parent, attr, module.layer)

        return self.model

if __name__ == '__main__':

    #скачать модель 
    model = AutoModelForCausalLM.from_pretrained(CHECK / 'phaseA')
    tokenizer = AutoTokenizer.from_pretrained(CHECK / 'phaseA')
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    #скачать данные 
    data = np.memmap(DATA / 'phaseB.bin', mode = 'r', dtype = np.uint16)
    eval_data = np.memmap(DATA / 'phaseA.bin', mode = 'r', dtype = np.uint16)

    #обернуть модель : LoRA 
    r = 4
    alpha=8
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    lora_model = LoRAModel(model, r, alpha, targets)
    lora_model.to(device)

    tr = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in lora_model.parameters())
    print(f"{tr:,} / {tot:,} = {tr/tot:.1%}")

    #оптимизатор
    params = [p for p in lora_model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr = 0.0001)

    #потренировать по циклам
    N_iter = 1000
    batch_size = 2
    block = 512

    #включить логи
    cfg = dict(phase="B", mode="LoRA adapters + embeddings", lr=1e-4, n_iter=N_iter,
                    block=block, batch_size=batch_size, vocab_size=len(tokenizer),
                    device=device, data_tokens=len(data))
            
    window = deque(maxlen=50)
    history = []
    pbar = tqdm(range(N_iter))

    #тренировочный цикл
    for i in pbar:
        optimizer.zero_grad()

        #forward pass
        x, y = get_batch(data, batch_size, block, device)
        out = lora_model(x)
        logits = out.logits.reshape(-1, out.logits.shape[-1])
        true_values = y.view(-1)
        loss = F.cross_entropy(logits, true_values)

        #backward pass
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0) #помогает не взрываться градиенту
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
            rec["eval_loss"] = evaluate(lora_model, eval_data, batch_size, block, device)

        history.append(rec)

    merged = lora_model.merge()
    merged.save_pretrained(CHECK / 'phaseB')
    tokenizer.save_pretrained(CHECK / 'phaseB')
    save_json_result({"config": cfg, "history": history}, RESULTS / 'phase_b_history.json')
        

