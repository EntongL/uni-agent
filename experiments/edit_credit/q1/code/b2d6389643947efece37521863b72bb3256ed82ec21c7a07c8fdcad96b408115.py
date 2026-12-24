import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     B, C, H, S,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.num_programs(0)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    for t in tl.range(pid, B * S, n):
        b = t // S
        s = t % S
        best = tl.full((1,), float("-inf"), dtype=x_ptr.dtype.element_ty)
        for h in range(H):
            base = x_ptr + b * C * H * S + h * S + s
            ptr = base + offs_c * H * S
            v = tl.load(ptr, mask=mask_c)
            best = tl.maximum(best, tl.max(v, 0))
        best = tl.max(best, 0)
        val = tl.log2(best)
        for c in range(C):
            tl.store(out_ptr + b * C * S + c * S + s, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, S = x.shape
        out = torch.empty((B, C, 1, S), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (65535,)
        _max_log2_kernel[grid](x, out, B, C, H, S, BLOCK_C=BLOCK_C)
        return out
