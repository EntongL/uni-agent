import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_round_kernel(table_ptr, idx_ptr, out_ptr,
                      M, D,
                      BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_m = offs_m < M
    mask_d = offs_d < D
    mask2 = mask_m[:, None] & mask_d[None, :]
    idx = tl.load(idx_ptr + offs_m, mask=mask_m, other=0)
    row_base = idx[:, None].to(tl.int64) * D
    elem = row_base + offs_d[None, :]
    vals = tl.load(table_ptr + elem, mask=mask2, other=0.0)
    # torch.round semantics: half to even. floor(x+0.5) then back off on even ties.
    up = tl.floor(vals + 0.5)
    lf = tl.floor(vals)
    tie = tl.equal(up, lf)
    even = (tl.to(lf, tl.int32) % 2 == 0)
    vals = tl.where(tie & even, up - 1.0, up)
    out_elem = offs_m[:, None].to(tl.int64) * D + offs_d[None, :]
    tl.store(out_ptr + out_elem, vals, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty((vocab_size, embedding_dim)))
        nn.init.normal_(self.weight, 0.0, 1.0)

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        D = self.embedding_dim
        w = self.weight
        out = torch.empty((M, D), device=x.device, dtype=w.dtype)
        BLOCK_M = 32
        BLOCK_D = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(D, BLOCK_D))
        _emb_round_kernel[grid](w, x, out, M, D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D)
        return out
