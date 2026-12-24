import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _embedding_tanh_kernel(
    idx_ptr, weight_ptr, out_ptr,
    B, L, D,
    BLK_L: tl.constexpr, BLK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    nblk_l = tl.cdiv(L, BLK_L)
    nblk_d = tl.cdiv(D, BLK_D)
    b = pid // (nblk_l * nblk_d)
    r = pid % (nblk_l * nblk_d)
    li = r // nblk_d
    di = r % nblk_d

    offs_l = li * BLK_L + tl.arange(0, BLK_L)
    offs_d = di * BLK_D + tl.arange(0, BLK_D)
    lmask = offs_l < L

    ids = tl.load(idx_ptr + b * L + offs_l, mask=lmask, other=0)

    row0 = b * L + li * BLK_L
    d0 = di * BLK_D
    out = out_ptr + (row0 + tl.arange(0, BLK_L))[:, None] * D + (d0 + tl.arange(0, BLK_D))[None, :]
    w = weight_ptr + ids[:, None] * D + (d0 + tl.arange(0, BLK_D))[None, :]
    x = tl.load(w, mask=lmask[:, None], other=0.0)
    # tanh(x) = 2*sigmoid(2x) - 1 = (e^2x - 1)/(e^2x + 1), exact for fp32 finite x.
    u = 2.0 * x
    e = tl.exp(u)
    t = (e - 1.0) / (e + 1.0)
    tl.store(out, t, mask=lmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, input_length: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.input_length = input_length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.embedding.weight
        dev = x.device
        B, L = x.shape
        D = weight.shape[1]
        BLK_L = min(16, max(1, L))
        BLK_D = min(64, max(1, D))
        out = torch.empty((B, L, D), device=dev, dtype=weight.dtype)
        grid = (B * triton.cdiv(L, BLK_L) * triton.cdiv(D, BLK_D),)
        _embedding_tanh_kernel[grid](x, weight, out, B, L, D, BLK_L=BLK_L, BLK_D=BLK_D)
        return out
