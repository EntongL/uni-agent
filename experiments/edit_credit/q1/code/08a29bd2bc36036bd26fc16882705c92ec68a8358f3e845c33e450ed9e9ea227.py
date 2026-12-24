import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_sig_gather_kernel(W, IDX, Out,
                           NE, D,
                           R, C, RSTRIDE,
                           BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    valid_r = rr < R
    valid_c = cc < C
    valid = valid_r & valid_c
    idx = tl.load(IDX + rr * RSTRIDE + cc, mask=valid, other=0)
    w = tl.load(W + idx * D + cc, mask=valid, other=0.0)
    o = tl.sigmoid(w)
    tl.store(Out + rr * D + cc, o, mask=valid)


@triton.jit
def _emb_sig_fallback_kernel(W, IDX, Out,
                             NE, D,
                             R, C, RSTRIDE,
                             BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    valid_r = rr < R
    valid_c = cc < C
    valid = valid_r & valid_c
    row_out = tl.load(IDX + rr * RSTRIDE + cc, mask=valid, other=0)
    offs = tl.arange(0, D)
    w = tl.load(W + row_out[:, None] * D + offs[None, :], mask=valid[:, None], other=0.0)
    o = tl.sigmoid(w)
    tl.store(Out + rr[:, None] * D + offs[None, :], o, mask=valid[:, None])


def _next_pow2(n):
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, input_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.input_shape = input_shape
        self.w = nn.Parameter(torch.empty(num_embeddings, embedding_dim, dtype=torch.float32))

    def forward(self, x):
        w = self.w
        dev = w.device
        idx = x.to(torch.int32)
        R, C = x.shape[0], x.shape[1]
        D = self.embedding_dim
        rstride = idx.stride(0)
        out = torch.empty((R, D), device=dev, dtype=w.dtype)

        BC = _next_pow2(D)
        BR = _next_pow2(max(1, min(R, 64)))
        if BR * BC > 1024:
            BC = max(1, 1024 // BR)
        BR = _next_pow2(max(1, min(R, 1024 // BC)))
        BR = max(1, BR)
        grid = (triton.cdiv(R, BR), triton.cdiv(D, BC))

        use_gather = True
        try:
            _emb_sig_gather_kernel[grid](w, idx, out,
                                         self.num_embeddings, D,
                                         R, C, rstride,
                                         BLOCK_R=BR, BLOCK_C=BC)
        except Exception:
            use_gather = False

        if not use_gather:
            BF = _next_pow2(D)
            BRf = _next_pow2(max(1, min(R, 32)))
            if BRf * BF > 4096:
                BRf = _next_pow2(max(1, 4096 // BF))
                BRf = max(1, BRf)
            gridf = (triton.cdiv(R, BRf),)
            _emb_sig_fallback_kernel[gridf](w, idx, out,
                                            self.num_embeddings, D,
                                            R, C, rstride,
                                            BLOCK_R=BRf, BLOCK_C=BF)
        return out
