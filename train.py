import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
import tiktoken as tk

import os
import random
import numpy as np
import time

import wandb

import json

from model import *


enc = tk.get_encoding("gpt2")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

torch.set_default_device(device)
torch.set_float32_matmul_precision("high")

B, T, C, n_heads, n_layers, vocab_size = (4, 32, 64, 8, 6, 256)

def norm(x: torch.Tensor):
    return F.rms_norm(x, (x.size(-1),) )
    
rope = RoPE(C, T)
assert rope(torch.randn(B, T, C)).size() == (B, T, C)
print("rope working")

mha = MultiHeadAttention(C, n_heads, RoPE(C, T))
assert mha(torch.randn(B, T, C)).size() == (B, T, C)
print("mha working")
    
mlp = MultiLayerPerceptron(C, C * 4, C)
assert mlp(torch.randn(B, T, C)).size() == (B, T, C)
print("mlp working")

db = DecoderBlock(C, n_heads, RoPE(C, T))
assert db(torch.randn(B, T, C)).size() == (B, T, C)
print("decoder block working")

gpt = GPT(C, n_heads, n_layers, vocab_size)
assert gpt(torch.randint(0, vocab_size, (B, T))).size() == (B, T, vocab_size)
print("gpt working")

class ShardDataLoader():
    def __init__(self, B: int, T: int, split: str, base_path: str):
        assert split in {"train", "test", "validation"}
        self.split = split
        self.base_path = base_path

        self.current_shard = 0
        self.current_pos = 0

        self.B = B
        self.T = T

        self.shards = [s for s in os.listdir(base_path) if s.startswith(self.split)]

        self.load_new_shard()
    def load_new_shard(self):
        if self.current_shard >= len(self.shards):
            self.current_shard = 0
        self.data = torch.tensor(np.load(self.base_path + self.shards[self.current_shard]), dtype=torch.long).to(device)
        self.current_shard_length = len(self.data)
        self.current_shard += 1

    def next(self):
        try:
            buf = self.data[self.current_pos : self.current_pos + self.B * self.T + 1]
            xbuf = buf[:-1].view(self.B, self.T)
            ybuf = buf[1:].view(self.B, self.T)
            self.current_pos += self.B * self.T
            return xbuf, ybuf
        except:
            self.load_new_shard()
            return self.next()


    
max_steps = 10000
batch_size = 8
seq_len = 512
grad_accum_steps = 16
lr = 6e-4
cooldown_frac = 0.1

def get_lr(it):
    progress = it / max_steps
    if progress > (1-cooldown_frac):
        cooldown_progress = (1-progress) / cooldown_frac
        return cooldown_progress * lr + (1-cooldown_progress) * 0.1 * lr
    else:
        return lr

log_every = 10
test_every = 1000

d_model = 768
n_heads = 12
n_layers = 12
rope_base = 10000

betas = (0.9, 0.999)

data_dir = "tinystories/"
save_dir =  "models/" + "".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(10)) + "/"
max_saves = 10

if not os.path.isdir(save_dir):
    os.mkdir(save_dir)

model_config = {
    "seq_len": seq_len,
    "d_model": d_model,
    "n_heads": n_heads,
    "n_layers": n_layers,
    "rope_base": rope_base,
}

with open(save_dir + "config.json", "w") as f:
    f.write(json.dumps(model_config))

model = GPT(
    d_model=d_model,
    n_heads=n_heads,
    n_layers=n_layers,
    vocab_size=enc.n_vocab,
    rope_cache_len=seq_len,
    rope_base=rope_base
)

print("model created")

optim = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas)
print("optimizer setup")
train_dl = ShardDataLoader(batch_size, seq_len, "train", data_dir)
test_dl = ShardDataLoader(batch_size, seq_len, "validation", data_dir)
print("dataloaders created")


run = wandb.init(
    project="TransformerV5",
    config={
        "max_steps": max_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_accum_steps": grad_accum_steps,
        "total_batch_size": batch_size * seq_len * grad_accum_steps,
        "lr": lr,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "rope_base": rope_base,
    }
)


run.watch(model)

print("wandb run created")
print("Beginnning Training")
print("="*100)

model = torch.compile(model, dynamic=False)

for step in range(max_steps):
    t0 = time.time()
    xs, ys = train_dl.next()

    optim.zero_grad()

    total_loss = 0.0
    for micro_step in range(grad_accum_steps):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits, loss = model(xs, ys)

        loss = loss / grad_accum_steps
        total_loss += loss.detach()
        loss.backward()

    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    step_lr = get_lr(step)
    for g in optim.param_groups:
        g["lr"] = step_lr

    optim.step()

    run.log({
        "loss": total_loss.item(),
        "grad norm": grad_norm,
        "lr": lr,
    })

    if step % log_every == 0:
        time_taken = time.time() - t0
        if step % test_every == 0:
            with torch.no_grad():
                x_test, y_test = test_dl.next()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    test_logits, test_loss = model(x_test, y_test)
                print(f"step {step} | loss {total_loss.item():.4f} | test loss {test_loss.item():.4f} | norm {grad_norm:.4f} | time {(time_taken):.4f} | tok/s {batch_size * seq_len * grad_accum_steps/ time_taken :.1f}")
                run.log({
                    "test loss": test_loss.item()
                })
                torch.save(model.state_dict(), f"{save_dir}model_{step}.pth")
                torch.save(optim.state_dict(), f"{save_dir}optim_latest.pth")
                if len(os.listdir(save_dir)) > max_saves:
                    os.remove(save_dir + os.listdir(save_dir)[0])
        else:
            print(f"step {step} | loss {total_loss.item():.4f} | norm {grad_norm:.4f} | time {time_taken:.4f} | tok/s {batch_size * seq_len * grad_accum_steps / time_taken :.1f}")
        