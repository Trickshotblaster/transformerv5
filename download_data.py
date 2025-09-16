from datasets import load_dataset
import tiktoken
import numpy as np
from tqdm import tqdm


folder_name = "tinystories"

enc = tiktoken.get_encoding("gpt2")

data = load_dataset("roneneldan/TinyStories")
#print("shuffling")
#data = data.shuffle().flatten_indices()
#print("shuffled")
shard_length = 50000000
batch_size = 10

eot = enc.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})



def save_shard(shard, split, idx):
    s = np.array(shard, dtype=np.int32)
    np.save(f"{folder_name}/{split}_{idx}.npy", s)

for s in ("train", "validation"):
    split = data[s]
    current_shard = []
    shard_idx = 0
    for i, examples in zip(tqdm(range(len(split) // batch_size)), split.iter(batch_size=batch_size)):

        outs = enc.encode("<|endoftext|>" + "<|endoftext|>".join(examples["text"]), allowed_special={"<|endoftext|>"})
        current_shard.extend(outs)
        if len(current_shard) >= shard_length:
            save_shard(current_shard, s, shard_idx)
            current_shard = []
            shard_idx += 1

    save_shard(current_shard, s, shard_idx)
