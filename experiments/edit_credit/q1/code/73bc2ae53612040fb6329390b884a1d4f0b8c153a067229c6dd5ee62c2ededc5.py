import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, n, decimals, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    scale = tl.exp2(tl.log2(10.0) * decimals.to(tl.float32))
    offset = pid * BLOCK
    while offset < n:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # round-half-to-even to `decimals` decimals (matches torch.round)
        xs = x * scale
        fl = tl.floor(xs)
        fr = tl.floor(xs - 0.5) + 1.0
        diff = fl - fr
        xr = tl.where(diff < 0.0, fl, tl.where(diff > 0.0, fr, 0.5 * (fl + fr)))
        xr = xr / scale
        isinf = (xr == float("inf")) | (xr == float("-inf"))
        tl.store(out_ptr + idx, isinf.to(tl.int8), mask=mask)
        offset += npg * BLOCK


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK = 256
        grid = (256,)
        _round_isinf_kernel[grid](x, out, n, self.round_decimals, BLOCK=BLOCK)
        return out
