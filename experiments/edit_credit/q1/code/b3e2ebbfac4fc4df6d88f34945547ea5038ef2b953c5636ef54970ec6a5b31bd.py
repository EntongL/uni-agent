import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embed_clip_direct(x_ptr, w_ptr, out_ptr, D, max_norm, BD: tl.constexpr):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BD)
    dmask = offs_d < D
    idx = tl.load(x_ptr + pid)
    idx64 = idx.to(tl.int64)
    val = tl.load(w_ptr + idx64 * D + offs_d, mask=dmask, other=0.0)
    val = tl.minimum(tl.maximum(val, 0.0), max_norm)
    tl.store(out_ptr + pid.to(tl.int64) * D + offs_d, val, mask=dmask)


@triton.jit
def _embed_clip_loop(x_ptr, w_ptr, out_ptr, M, D, max_norm,
                     BM: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BD)
    dmask = offs_d < D
    offs_m = tl.arange(0, BM)
    for start in range(pid, M, 256):
        base = start * BM
        rmask = (offs_m + base) < M
        idx = tl.load(x_ptr + base + offs_m, mask=rmask, other=0)
        wrow = idx.to(tl.int64) * D
        val = tl.load(w_ptr + wrow[:, None] + offs_d[None, :],
                      mask=(rmask[:, None]) & dmask[None, :], other=0.0)
        val = tl.minimum(tl.maximum(val, 0.0), max_norm)
        ooffs = (offs_m + base).to(tl.int64)[:, None] * D + offs_d[None, :]
        tl.store(out_ptr + ooffs, val, mask=(rmask[:, None]) & dmask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_norm):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.max_norm = max_norm
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim)))

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        D = self.embedding_dim
        x1d = x.reshape(-1)
        w = self.weight
        out = torch.empty((M, D), dtype=w.dtype, device=x.device)
        if M == 0 or D == 0:
            return out
        BD = triton.next_power_of_2(max(D, 1))
        max_norm = float(self.max_norm)
        if M <= 256:
            _embed_clip_direct[(M,)](x1d, w, out, D, max_norm, BD)
        else:
            _embed_clip_loop[(256,)](x1d, w, out, M, D, max_norm, 1, BD)
        return out


def get_inputs():
    return [torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)]


def get_init_inputs():
    return [10, 5, 2.0]
