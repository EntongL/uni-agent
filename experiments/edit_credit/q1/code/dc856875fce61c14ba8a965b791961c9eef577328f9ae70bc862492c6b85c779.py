import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    decimals,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        scale = tl.exp2(tl.log2(10.0) * decimals)
        xs = x * scale
        pos = tl.floor(xs + 0.5)
        neg = tl.ceil(xs - 0.5)
        xr = tl.where(xs >= 0.0, pos, neg) / scale
        inf_val = tl.full([1], float("inf"), tl.float32)
        isinf = xr == inf_val
        tl.store(out_ptr + offsets, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.bool)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](
            x,
            out,
            n,
            self.round_decimals,
            BLOCK=BLOCK,
        )
        return out
