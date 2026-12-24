import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Y, R, INNER, BLOCK_SIZE: tl.constexpr):
    # 1D grid over total output elements (R * INNER). Each output row
    # (contiguous block of INNER elements) maps to source row = out_row // R.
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
        if torch.is_tensor(repeat_times):
            repeat_times = int(repeat_times.item())
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        R = self.repeat_times
        if torch.is_tensor(R):
            R = int(R.item())
        x = x.contiguous()
        inner = int(x.numel() // x.shape[0])
        n_rows = x.shape[0]
        out = torch.empty((n_rows * R, *x.shape[1:]), dtype=x.dtype, device=x.device)
        total_out = R * inner
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x, out, R, inner, BLOCK_SIZE=BLOCK_SIZE)
        return out
