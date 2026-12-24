import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Out, N, R, C: tl.constexpr, RBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // (R // RBLOCK)
    r0 = (pid % (R // RBLOCK)) * RBLOCK
    rb = r0 + tl.arange(0, RBLOCK)
    c = tl.arange(0, C)
    # X is contiguous [N, C, R]; gather the (C, RBLOCK) tile for fixed n, r-slice.
    xptr = X + (n * C + c)[:, None] * R + rb[None, :]
    vals = tl.load(xptr)
    mx = tl.max(vals, axis=0)  # [RBLOCK], reduce over the channel axis
    tl.store(Out + n * R + rb, tl.log2(mx))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, S = x.shape
        R = H * S
        out = torch.empty((N, H, S), dtype=x.dtype, device=x.device)
        RBLOCK = 8192
        grid = (N * (R // RBLOCK),)
        _probe_kernel[grid](x, out, N, R, C, RBLOCK=RBLOCK)
        return out
