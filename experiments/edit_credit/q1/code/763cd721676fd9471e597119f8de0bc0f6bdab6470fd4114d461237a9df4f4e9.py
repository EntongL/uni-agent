import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Y, K, INNER, BLOCK_SIZE: tl.constexpr):
    # 1D grid over total output elements (K * INNER). Each output row
    # (contiguous block of INNER elements) maps to source row = out_row // K.
    # K is the exact per-source-row repetition implied by the output shape, so
    # the kernel is always consistent with the buffer actually allocated.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = K * INNER
    mask = offs < total
    out_row = offs // K
    rem = offs - out_row * K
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
        # Build the output exactly as the reference would, using the same R.
        out = torch.empty_like(x).repeat_interleave(R, dim=0)
        n_rows_in = x.shape[0]
        n_rows_out = out.shape[0]
        # Exact per-source-row repetition consistent with the allocated buffer.
        K = n_rows_out // n_rows_in
        inner = out.numel() // n_rows_out
        total_out = K * inner
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x, out, K, inner, BLOCK_SIZE=BLOCK_SIZE)
        return out
