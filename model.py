import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

torch.set_default_device(device)
torch.set_float32_matmul_precision("high")


def norm(x: torch.Tensor):
    return F.rms_norm(x, (x.size(-1),) )

class RoPE(nn.Module):
    def __init__(self, d_model: int, cache_len: int, base: int = 10000):
        super().__init__()
        self.d_model = d_model
        self.base = base
        
        freqs = 1.0 / (base ** (torch.arange(d_model // 2) / (d_model // 2)))
        
        t = torch.arange(cache_len)

        freqs = torch.einsum("t,f->tf", t, freqs)

        self.register_buffer("cos", torch.cos(freqs), persistent=False)
        self.register_buffer("sin", torch.sin(freqs), persistent=False)
        
    def forward(self, x: torch.Tensor):
        B, T, C = x.size()
        cos = self.cos[:T, :].unsqueeze(0)
        sin = self.sin[:T, :].unsqueeze(0)
        evens = x[..., ::2]
        odds = x[..., 1::2]
        return torch.stack([evens * cos - odds * sin, evens * sin + odds * cos], dim=-1).reshape_as(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rope: RoPE):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        self.rope = rope

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)

        self.wo = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor):
        B, T, C = x.size()
    
        Q = norm(self.rope(self.wq(x)).view(B, T, self.n_heads, -1).transpose(1, 2))
        K = norm(self.rope(self.wk(x)).view(B, T, self.n_heads, -1).transpose(1, 2))
        V = self.wv(x).view(B, T, self.n_heads, -1).transpose(1, 2)

        attn_scores = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

        return self.wo(attn_scores.transpose(1, 2).contiguous().view(B, T, C))


class MultiLayerPerceptron(nn.Module):
    def __init__(self, in_size: int, hidden_size: int, out_size: int):
        super().__init__()
        self.in_size = in_size
        self.hidden_size = hidden_size
        self.out_size = out_size

        self.l1 = nn.Linear(in_size, hidden_size)
        self.act = nn.ReLU()
        self.l2 = nn.Linear(hidden_size, out_size)
    
    def forward(self, x: torch.Tensor):
        return self.l2(torch.pow(self.act(self.l1(x)), 2))


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rope: RoPE):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        self.mha = MultiHeadAttention(d_model, n_heads, rope)

        self.mlp = MultiLayerPerceptron(d_model, d_model * 4, d_model)

    def forward(self, x: torch.Tensor):
        x = x + self.mha(norm(x))
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, vocab_size: int, rope_cache_len: int = 512, rope_base: int = 10000):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.vocab_size = vocab_size

        self.emb = nn.Embedding(vocab_size, d_model)

        self.rope = RoPE(d_model, rope_cache_len, rope_base)

        self.blocks = nn.ModuleList(DecoderBlock(d_model, n_heads, self.rope) for i in range(n_layers))

        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: torch.Tensor, ys: torch.Tensor | None = None):
        B, T = x.size()

        x = norm(self.emb(x))

        for block in self.blocks:
            x = block(x)
        
        out = self.out_proj(norm(x))
        if ys is None:
            return out
        else:
            return out, F.cross_entropy(out.view(-1, out.size(-1)), ys.view(-1))