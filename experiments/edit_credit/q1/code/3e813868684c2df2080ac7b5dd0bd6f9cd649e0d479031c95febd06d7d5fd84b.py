import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_deg2rad_kernel(
    x_ptr, out_ptr, n, repeats,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    src_idx = offs // repeats
    src = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    result = src * (3.141592653589793 / 180.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, deg2rad_value):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.deg2rad_value = deg2rad_value

    def forward(self, x):
        x = x.contiguous()
        n = x.numel() * self.repeat_interleave_repeats
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _repeat_interleave_deg2rad_kernel[grid](
            x, out, n, self.repeat_interleave_repeats, BLOCK=BLOCK,
        )
        return out
