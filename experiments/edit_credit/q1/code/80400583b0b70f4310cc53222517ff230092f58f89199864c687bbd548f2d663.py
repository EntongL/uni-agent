import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_kernel(
    x_ptr, w_ptr, out_ptr,
    N, D, V,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]

    xv = tl.load(x_ptr + offs_n, mask=mask_n, other=0)
    sf = tl.where(xv > 0, 1.0, tl.where(xv < 0, -1.0, 0.0))
    s = sf.to(tl.int32)

    # Reference embedding index is the raw signed value; valid baselines keep it
    # in [0, V). Clamp ONLY the address row to [0, V-1] for pointer safety on any
    # out-of-range signed element (such elements cannot appear in a valid baseline,
    # where torch.embedding itself would fault). In-range rows are untouched.
    row = tl.where(s < 0, 0, tl.where(s >= V, V - 1, s))
    w_ptrs = w_ptr + row[:, None] * D + offs_d[None, :]
    vals = tl.load(w_ptrs, mask=mask, other=0.0)
    out_ptrs = out_ptr + offs_n[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        w = self.embedding.weight
        D = w.shape[1]
        V = w.shape[0]
        xshape = x.shape
        xf = x.reshape(-1)
        N = xf.numel()

        out = torch.empty(xshape + (D,), device=x.device, dtype=w.dtype)
        of = out.reshape(N, D)
        if N == 0:
            return out

        BLOCK_D = 64
        if D % BLOCK_D != 0:
            BLOCK_D = triton.next_power_of_2(D)
        if BLOCK_D < 1:
            BLOCK_D = 1
        BLOCK_N = 32

        nDtiles = triton.cdiv(D, BLOCK_D)
        nNtiles = triton.cdiv(N, BLOCK_N)
        grid = (nNtiles, nDtiles)
        _sign_embed_kernel[grid](
            xf, w, of,
            N, D, V,
            BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        )
        return out
