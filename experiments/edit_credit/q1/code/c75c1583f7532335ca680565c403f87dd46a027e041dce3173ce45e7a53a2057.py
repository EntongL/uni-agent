import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    round_decimals,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    n_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # torch.round with decimals: round(x * 10^d) / 10^d
        scale = tl.exp2(tl.log2(10.0) * round_decimals)
        scaled = x * scale
        rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
        result = rounded / scale
        isinf = (result == float("inf")) | (result == float("-inf"))
        tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x, dtype=torch.bool)
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](
            x,
            out,
            n_elements,
            self.round_decimals,
            BLOCK=BLOCK,
        )
        return out
