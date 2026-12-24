import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    B, N, D, C,
    DIVISOR,
    BS,
    SPB,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    s0 = tl.program_id(1)
    if b >= B:
        return
    t1v = tl.load(t1_ptr + tl.arange(0, SPB))
    t2v = tl.load(t2_ptr + tl.arange(0, SPB))
    base_out = b * C * D
    for s in range(s0, D, BS):
        idx = s + tl.arange(0, BLOCK)
        m = idx < D
        val = tl.load(x_ptr + (b * N + tl.arange(0, N)) * D + idx, mask=m, other=0.0) / DIVISOR
        tl.store(out_ptr + base_out + tl.arange(0, N) * D + idx, val, mask=m)
        tl.store(out_ptr + base_out + N * D + tl.arange(0, SPB) * D + idx, t1v, mask=m)
        tl.store(out_ptr + base_out + (N + SPB) * D + tl.arange(0, SPB) * D + idx, t2v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, N, H, W = x.shape
        C = self.channels
        D = H * W
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        BS = 64
        grid = (B, triton.cdiv(D, BS))
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, N, D, C,
            self.divisor,
            BS,
            N,
            BLOCK=8192,
        )
        return out
