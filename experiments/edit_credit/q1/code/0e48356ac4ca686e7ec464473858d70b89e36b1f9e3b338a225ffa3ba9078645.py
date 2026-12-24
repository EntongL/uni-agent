import torch
import triton
import triton.language as tl


@triton.jit
def _prod_exp_kernel(x_ptr, out_ptr, channels, hw, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // channels
    ch = pid % channels
    base = x_ptr + (batch * channels + ch) * hw
    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        vals = tl.load(base + offs, mask=mask, other=1.0)
        acc = acc * vals
    result = tl.exp(acc)
    out_offs = tl.arange(0, BLOCK_HW)
    tl.store(out_ptr + batch * BLOCK_HW + out_offs, result, mask=out_offs < 1)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, seed=123):
        super().__init__()
        torch.manual_seed(seed)
        self.tensor = torch.nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch, 1, 1, 1), device=x.device, dtype=torch.float32)
        grid = (batch * channels,)
        _prod_exp_kernel[grid](x, out, channels, hw, BLOCK_HW=1024)
        return out
