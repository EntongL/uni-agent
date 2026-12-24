import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    N, in_c,
    BLOCK: tl.constexpr,
):
    # out[b, c, h, w] = expm1(x[b, c, h, w]) + bias[c]
    nprog = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0 * BLOCK, N, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < N
        c = (idx // (N // in_c)) % in_c
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0)
        bv = tl.load(bias_ptr + c, mask=mask, other=0.0)
        res = tl.exp(xv) - 1.0 + bv
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C, H, W), dtype=x.dtype, device=x.device)
        n = out.numel()
        BLOCK = 8192
        grid = (256,)
        _expm1_bias_kernel[grid](
            x, self.bias, out,
            n, C,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
