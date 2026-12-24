import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_kernel(x_ptr, cnt_ptr, idx_ptr, out_ptr, N, d1,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    nz = x != 0
    inf = tl.abs(x) == float("inf")

    # row (dim0) and col (dim1) index of each element
    r = offs // d1
    c = offs % d1

    # running write offset into the nonzero index tensor
    base = tl.atomic_add(cnt_ptr, tl.sum(nz.to(tl.int32), axis=0))
    pos = base + tl.cumsum(nz.to(tl.int32), axis=0) - 1

    tl.store(idx_ptr + pos * 2, r, mask=nz)
    tl.store(idx_ptr + pos * 2 + 1, c, mask=nz)
    tl.store(out_ptr + pos, inf, mask=nz)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        d1 = x.shape[1]

        cnt = torch.zeros(1, dtype=torch.int32, device=x.device)
        idx = torch.empty(N * 2, dtype=torch.int64, device=x.device)
        out = torch.empty(N, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _nonzero_isinf_kernel[grid](x, cnt, idx, out, N, d1, BLOCK_SIZE=BLOCK_SIZE)

        k = int(cnt.item())
        return out[:k]
