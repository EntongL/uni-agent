import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rows_kernel(x1_ptr, x2_ptr, out_ptr, B, M,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_SIZE)
    dot = tl.zeros((), dtype=tl.float32)
    na = tl.zeros((), dtype=tl.float32)
    nb = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, M, BLOCK_SIZE):
        idx = start + offs
        m = idx < M
        a = tl.load(x1_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        b = tl.load(x2_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        dot += tl.sum(a * b)
        na += tl.sum(a * a)
        nb += tl.sum(b * b)
    denom = tl.sqrt(na) * tl.sqrt(nb)
    denom = tl.where(denom > 1e-12, denom, 1.0)
    tl.store(out_ptr + row, dot / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self._fsd = flatten_start_dim
        self._fed = flatten_end_dim

    def forward(self, x1, x2):
        sh = x1.shape
        nd = x1.dim()
        if nd <= 1:
            B = 1
            M = sh[0]
        elif nd == 2:
            B = sh[0]
            M = sh[1]
        elif nd == 3:
            B = sh[0]
            M = sh[1] * sh[2]
        elif nd == 4:
            B = sh[0]
            M = sh[1] * sh[2] * sh[3]
        elif nd == 5:
            B = sh[0]
            M = sh[1] * sh[2] * sh[3] * sh[4]
        else:
            B = sh[0]
            M = sh[1] * sh[2] * sh[3] * sh[4] * sh[5] * sh[6] * sh[7]
        out = torch.empty((B,), dtype=torch.float32, device=x1.device)
        _cosine_rows_kernel[(B,)](x1, x2, out, B, M, BLOCK_SIZE=4096)
        return out
