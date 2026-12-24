import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     H, S, N,
                     BLK: tl.constexpr):
    pid = tl.program_id(0)

    base = x_ptr + pid * N

    best = tl.full((1,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    offs = tl.arange(0, BLK)
    mask = offs < N
    for s in range(S):
        row = base + s * N
        v = tl.load(row + offs, mask=mask)
        best = tl.maximum(best, tl.max(v, 0))
    best = tl.max(best, 0)
    val = tl.log2(best)

    obase = out_ptr + pid * H
    for h in range(H):
        tl.store(obase + h, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, S = x.shape
        N = H * S
        out = torch.empty((B, C, 1, S), dtype=x.dtype, device=x.device)
        BLK = triton.next_power_of_2(N)
        _max_log2_kernel[(B,)](x, out, H, S, N, BLK=BLK)
        return out
