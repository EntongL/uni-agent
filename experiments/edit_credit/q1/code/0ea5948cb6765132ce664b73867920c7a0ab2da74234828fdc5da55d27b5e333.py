import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    X, O,
    R, D0, D1, D2,
    R2: tl.constexpr,
    BLOCK_D1D2: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.program_id(1)

    # each c covers a contiguous tile of size BLOCK_D1D2 within the flattened (D1, D2)
    offs_d1d2 = c * BLOCK_D1D2 + tl.arange(0, BLOCK_D1D2)
    mask_d1d2 = offs_d1d2 < (D1 * D2)

    x_base = X + r * (D0 * D1 * D2)
    o_base = O + (r * R2) * (D0 * D1 * D2)

    for k in range(R2):
        val = tl.load(x_base + offs_d1d2, mask=mask_d1d2)
        tl.store(o_base + k * (D0 * D1 * D2) + offs_d1d2, val, mask=mask_d1d2)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R2 = self.repeat_times
        x = x.contiguous()
        R, D0, D1, D2 = x.shape
        out = torch.empty((R * R2, D0, D1, D2), device=x.device, dtype=x.dtype)

        D1D2 = D1 * D2
        BLOCK_D1D2 = 128
        # number of tiles across the flattened (D1, D2) dimension
        num_c = (D1D2 + BLOCK_D1D2 - 1) // BLOCK_D1D2
        grid = (R, num_c)
        _repeat_interleave_kernel[grid](
            x, out, R, D0, D1, D2, R2=R2, BLOCK_D1D2=BLOCK_D1D2,
        )
        return out
