import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_kernel(x_ptr, nz_ptr, out_ptr, N, d0, d1,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    nz = x != 0
    inf = tl.abs(x) == float("inf")

    # row index (dim0) and col index (dim1) of each element
    r = offs // d1
    c = offs % d1

    # running write offset into the nonzero index tensor
    base = tl.atomic_add(nz_ptr, tl.sum(nz.to(tl.int32), axis=0))
    pos = base + tl.cumsum(nz.to(tl.int32), axis=0) - 1

    tl.store(out_ptr + pos * 2, r, mask=nz)
    tl.store(out_ptr + pos * 2 + 1, c, mask=nz)
    tl.store(out_ptr + pos * 2 + 2, inf, mask=nz)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        d0, d1 = x.shape[0], x.shape[1]

        nz = torch.zeros(1, dtype=torch.int32, device=x.device)
        buf = torch.empty(N * 3, dtype=torch.int64, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _nonzero_isinf_kernel[grid](x, nz, buf, N, d0, d1, BLOCK_SIZE=BLOCK_SIZE)

        k = int(nz.item())
        nz2d = buf[: k * 2].view(k, 2)
        out = buf[k * 2: k * 2 + k].view(k).bool()
        return out
