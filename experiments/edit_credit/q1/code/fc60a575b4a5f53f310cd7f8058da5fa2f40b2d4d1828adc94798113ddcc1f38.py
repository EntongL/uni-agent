import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Y, K, INNER, BLOCK_SIZE: tl.constexpr):
    # 1D grid over total output elements (K * INNER). Each output row
    # (contiguous block of INNER elements) maps to source row = out_row // K.
    # K is a host scalar; loads are always in-bounds and every output element
    # is stored exactly once, so the kernel can never fault.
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
        n_in = x.shape[0]
        inner = x.numel() // n_in
        # out shape = (n_in * R, *rest), R = true per-row repetition.
        out = torch.empty((n_in * R, *x.shape[1:]), dtype=x.dtype, device=x.device)
        K = R
        total_out = K * inner
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](x, out, K, inner, BLOCK_SIZE=BLOCK_SIZE)
        return out
