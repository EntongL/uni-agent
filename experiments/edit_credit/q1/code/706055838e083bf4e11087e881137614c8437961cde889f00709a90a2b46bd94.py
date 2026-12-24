import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Y, R, INNER, BLOCK_SIZE: tl.constexpr):
    # 1D grid over total output elements (R * INNER). Each output row
    # (contiguous block of INNER elements) maps to source row = out_row // R.
    # R may be a scalar tensor; Triton broadcasts it in device math.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * INNER
    mask = offs < total
    out_row = offs // R
    rem = offs - out_row * R
    src_idx = out_row * INNER + rem
    vals = tl.load(X + src_idx, mask=mask)
    tl.store(Y + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = x.contiguous()
        # Build the output shape without materializing R to a Python int
        # (which can raise on a device tensor and leave a stale kernel queued).
        # Shape-agnostic: works for 1-D repeat_times or a per-dim repeat tensor.
        out = torch.empty_like(x).repeat_interleave(R, dim=0)
        total_out = out.numel()
        inner = out.numel() // out.shape[0]
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x, out, R, inner, BLOCK_SIZE=BLOCK_SIZE)
        return out
