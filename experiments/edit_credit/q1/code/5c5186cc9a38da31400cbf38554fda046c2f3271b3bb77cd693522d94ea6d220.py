import torch
import triton
import triton.language as tl


@triton.jit
def _prod_exp_kernel(x_ptr, out_ptr, channels, hw, total, BLOCK_HW: tl.constexpr):
    num_progs = tl.num_programs(0)
    for item in range(tl.program_id(0), total, num_progs):
        batch = item // hw
        hw_idx = item % hw
        base = x_ptr + batch * channels * hw + hw_idx
        acc = 1.0
        for c in range(0, channels):
            vals = tl.load(base + c * hw)
            acc = acc * vals
        result = tl.exp(acc)
        tl.store(out_ptr + item, result)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, seed=123):
        super().__init__()
        torch.manual_seed(seed)
        self.tensor = torch.nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width
        total = batch * hw
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=torch.float32)
        grid = (256,)
        _prod_exp_kernel[grid](x, out, channels, hw, total, BLOCK_HW=32)
        return out
