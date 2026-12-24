import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_gather(x_ptr, w_ptr, out_ptr, N, V, ED, BLOCK_ED: tl.constexpr):
    pid = tl.program_id(0)
    NP = tl.num_programs(0)
    offs_ed = tl.arange(0, BLOCK_ED)
    mask_ed = offs_ed < ED
    for i in tl.range(pid, N, NP):
        xv = tl.load(x_ptr + i)
        pos = xv > 0
        neg = xv < 0
        s = tl.where(pos, 1, tl.where(neg, -1, 0))
        idx = s.to(tl.int64)
        idx = tl.where(idx < 0, idx + V, idx)
        base = idx * ED
        row = tl.load(w_ptr + base + offs_ed, mask=mask_ed)
        tl.store(out_ptr + i * ED + offs_ed, row, mask=mask_ed)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._ED = embedding_dim
        self._V = vocab_size

    def forward(self, x):
        ED = self._ED
        V = self._V
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out_flat = torch.empty((N, ED), device=x.device,
                               dtype=self.embedding.weight.dtype)
        if N > 0:
            BLOCK_ED = triton.next_power_of_2(ED)
            w_ptr = self.embedding.weight
            CAP = 32768
            grid = N if N <= CAP else CAP
            _sign_embed_gather[(grid,)](
                x_flat, w_ptr, out_flat, N, V, ED,
                BLOCK_ED=BLOCK_ED,
            )
        return out_flat.reshape(*orig_shape, ED)
