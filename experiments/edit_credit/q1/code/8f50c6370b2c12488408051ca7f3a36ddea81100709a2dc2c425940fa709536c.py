import torch
import triton
import triton.language as tl


@triton.jit
def _pow_min_kernel(x_ptr, out_ptr, n_cols, power_exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    acc = tl.full([BLOCK], float('inf'), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_cols
        vals = tl.load(base + offs, mask=mask, other=float('inf'))
        result = vals
        for _ in range(1, power_exponent):
            result = result * vals
        acc = tl.minimum(acc, result)
    result_min = tl.min(acc)
    tl.store(out_ptr + row, result_min)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent):
        super().__init__()
        self.power_exponent = power_exponent

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        _pow_min_kernel[(n_rows,)](
            x, out, n_cols, self.power_exponent, BLOCK=128,
        )
        return out
