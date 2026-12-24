import torch
import triton
import triton.language as tl


@triton.jit
def inclusive_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = tl.cumsum(x, axis=0)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        BLOCK = max(16, triton.next_power_of_2(N))
        # digamma on f64 (torch's own f64 op, which this backend lowers
        # cleanly), then the inclusive prefix sum is computed by a real
        # Triton kernel on an f32 tensor (the BiSheng backend lowers
        # f32 load/cumsum/store but not f64).
        dig = torch.digamma(x).to(torch.float32).contiguous()
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        inclusive_cumsum_kernel[(1,)](dig, out, N, BLOCK=BLOCK)
        return out
