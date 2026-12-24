import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(X_ptr, E_ptr, OUT_ptr, MN, K, KB: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    e0 = pid1 * KB
    e_offs = e0 + tl.arange(0, KB)
    e_v = tl.load(E_ptr + e_offs, mask=e_offs < K, other=float("-inf"))
    rbase = pid0 * 256
    found = tl.zeros((1,), dtype=tl.int32)
    for cb in range(0, 256):
        row = rbase + cb
        r_m = row < MN
        n_offs = tl.arange(0, 32)
        x = tl.load(X_ptr + row * 32 + n_offs, mask=r_m, other=float("-inf"))
        xeq = tl.sum(tl.where(x[:, None] == e_v[None, :], 1, 0).to(tl.int32), 1)
        found = found + (xeq > 0).to(tl.int32)
        if cb == 255:
            tl.store(OUT_ptr + pid0, found)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.zeros(elements_shape, dtype=torch.float32))

    def forward(self, x, elements):
        x = x.contiguous().float()
        elements = elements.contiguous().float()
        MN = int(x.numel())
        K = int(elements.numel())
        KB = 128
        KBc = triton.cdiv(K, KB)
        OUT = torch.empty(triton.cdiv(MN, 256) * KBc, dtype=torch.int32, device=x.device)
        _isin_any_kernel[(triton.cdiv(MN, 256), KBc)](x, elements, OUT, MN, K, KB=KB)
        return OUT.to(torch.int64).reshape(-1).any()
