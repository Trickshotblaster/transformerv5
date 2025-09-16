import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import GPT
import tiktoken

torch.set_default_device("cuda")
enc = tiktoken.get_encoding("gpt2")

temperature = 0.9
top_p = 0.8
top_k = 0
alpha_presence = 1
alpha_frequency = 1
alpha_decay = 0.997

max_len = 512
load_dir = "models/model1/"
checkpoint_name = "model_12000.pth"

compiled = True

with open(load_dir+"config.json", "r") as f:
    config = json.loads(f.read())

gpt = GPT(
    d_model=config["d_model"],
    n_heads=config["n_heads"],
    n_layers=config["n_layers"],
    vocab_size=enc.n_vocab,
    rope_base=config["rope_base"]
)

state_dict = {k.replace("_orig_mod.", ""): v for k, v in torch.load(load_dir+checkpoint_name, weights_only=True).items()}

eot = enc.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

gpt.load_state_dict(state_dict)

with torch.inference_mode():
    while (prompt := input("Enter a prompt: ")) != "q":
        print("="*50)
        print(prompt)
        tokens = enc.encode(prompt)
        occurences = {}
        while len(tokens) < max_len:
            logits = gpt(torch.tensor(tokens).unsqueeze(0).cuda())[:, -1, :]
            
            logits /= temperature

            if top_k != 0:
                logits[~torch.topk(logits).indices] = float("-inf")

            # from https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317
            if top_p != 0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                sorted_indices_to_remove = cumulative_probs > top_p

                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                logits[:, indices_to_remove] = float("-inf")

            for token in occurences:
                logits[:, token] -= (alpha_presence + occurences[token] * alpha_frequency)

            probs = F.softmax(logits, dim=-1)

            idx = torch.multinomial(probs, num_samples=1)

            for token in occurences:
                occurences[token] *= alpha_decay

            if not idx in occurences:
                occurences[idx] = 1
            else:
                occurences[token] += 1
            
            if idx == eot:
                break
            print(enc.decode([idx]), end="")
            tokens.append(idx)
            pass
        print()
        print("="*50)