
import math
import torch.nn as nn
from einops import rearrange
from fla.layers import KimiDeltaAttention
from fla.modules import FusedLinearCrossEntropyLoss, GatedMLP, ShortConvolution
from flash_attn.cute import flash_attn_func
SEQ_LEN, D_MODEL, N_LAYERS, N_HEADS, CONV_SIZE = 2048, 1024, 12, 8, 4


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(D_MODEL, D_MODEL, bias=False) for _ in range(3))
        self.q_conv, self.k_conv, self.v_conv = (ShortConvolution(D_MODEL, CONV_SIZE, activation=None) for _ in range(3))
        self.o_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)

    def forward(self, x):
        q = rearrange(self.q_conv(self.q(x))[0], "b t (h d) -> b t h d", h=N_HEADS)
        k = rearrange(self.k_conv(self.k(x))[0], "b t (h d) -> b t h d", h=N_HEADS)
        v = rearrange(self.v_conv(self.v(x))[0], "b t (h d) -> b t h d", h=N_HEADS)
        return self.o_proj(rearrange(flash_attn_func(q, k, v, causal=True)[0], "b t h d -> b t (h d)"))


class Block(nn.Module):
    def __init__(self, use_kda: bool):
        super().__init__()
        self.use_kda = use_kda
        self.n1, self.n2 = nn.RMSNorm(D_MODEL, eps=1e-6), nn.RMSNorm(D_MODEL, eps=1e-6)
        self.mixer = KimiDeltaAttention(hidden_size=D_MODEL, head_dim=D_MODEL // N_HEADS, num_heads=N_HEADS, conv_size=CONV_SIZE, safe_gate=True, lower_bound=-5.0, norm_eps=1e-6) if use_kda else Attention()
        self.mlp = GatedMLP(D_MODEL)
        self.mixer.o_proj.residual_init = self.mlp.down_proj.residual_init = True

    def forward(self, x):
        h = self.n1(x)
        x = x + (self.mixer(h)[0] if self.use_kda else self.mixer(h))
        return x + self.mlp(self.n2(x))


class Transformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, D_MODEL)
        self.blocks = nn.ModuleList([Block(i % 2 == 0) for i in range(N_LAYERS)])
        self.norm = nn.RMSNorm(D_MODEL, eps=1e-6)
        # standard from nanoGPT
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * N_LAYERS) if getattr(m, "residual_init", False) else 0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, y):
        x = self.emb(x)
        for block in self.blocks: x = block(x)
        return FusedLinearCrossEntropyLoss()(self.norm(x), y, self.emb.weight)