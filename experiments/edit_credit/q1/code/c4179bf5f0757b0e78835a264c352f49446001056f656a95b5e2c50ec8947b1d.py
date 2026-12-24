import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, O, R, D0, D1, D2, R2, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = (R * R2) * D0 * D1 * D2
    mask = idx < total
    d2 = idx % D2
    t1 = idx // D2
    d1 = t1 % D1
    t0 = t1 // D1
    k = t0 % R2
    r_out = t0 // R2
    r = r_out // R2
    flat = d1 * D2 + d2
    in_idx = r * (D0 * D1 * D2) + r_out * (D1 * D2) + flat
    val = tl.load(X + in_idx, mask=mask)
    tl.store(O + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R2 = self.repeat_times
        x = x.contiguous()
        R, D0, D1, D2 = x.shape
        out = torch.empty((R * R2, D0, D1, D2), device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK_SIZE = 1024
        grid = ((total + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _repeat_interleave_kernel[grid](
            x, out, R, D0, D1, D2, R2, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
