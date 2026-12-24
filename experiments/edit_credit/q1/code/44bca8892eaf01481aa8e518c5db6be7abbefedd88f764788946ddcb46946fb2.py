import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     C, H, S,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    s = tl.program_id(1)

    best = tl.full((1,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    for h in range(H):
        base = x_ptr + pid * C * H * S + h * S + s
        ptr = base + offs_c * H * S
        v = tl.load(ptr, mask=mask_c)
        best = tl.maximum(best, tl.max(v, 0))
    best = tl.max(best, 0)
    val = tl.log2(best)

    for c in range(C):
        tl.store(out_ptr + pid * C * S + c * S + s, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, S = x.shape
        out = torch.empty((B, C, 1, S), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(B, S)](x, out, C, H, S, BLOCK_C=BLOCK_C)
        return out
