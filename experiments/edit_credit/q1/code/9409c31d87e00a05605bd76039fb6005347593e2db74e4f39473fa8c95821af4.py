import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(A, B, Out):
    bidx = tl.program_id(0)
    rows = tl.arange(0, 4)
    cols_k = tl.arange(0, 4)
    cols_n = tl.arange(0, 4)
    # Load A[bidx]: [3, 4] padded to [4, 4]
    a = tl.load(A + bidx * 12 + rows[:, None] * 4 + cols_k[None, :],
                mask=rows[:, None] < 3, other=0.0)
    # Load B[bidx]: [4, 2] padded to [4, 4]
    bmat = tl.load(B + bidx * 8 + cols_k[:, None] * 2 + cols_n[None, :],
                   mask=cols_n[None, :] < 2, other=0.0)
    res = (a @ bmat) * 0.5  # [4, 4]
    # Store Out[bidx]: [3, 2]
    out_rows = tl.arange(0, 4)
    out_cols = tl.arange(0, 4)
    tl.store(Out + bidx * 6 + out_rows[:, None] * 2 + out_cols[None, :],
             res,
             mask=(out_rows[:, None] < 3) & (out_cols[None, :] < 2))


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        out = torch.empty(3, 3, 2, device=x1.device, dtype=x1.dtype)
        grid = (3,)
        _bmm_div_kernel[grid](x1, x2, out)
        return out
