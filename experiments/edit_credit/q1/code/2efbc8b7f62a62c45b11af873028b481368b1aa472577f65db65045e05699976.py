import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    R, S,
    BLOCK_S: tl.constexpr,
):
    """Reference: flatten(x) -> (R, S), then mean over dim 1, then + mean.

    x is the contiguous 4D input (N, C, H, W); its flattened view is (R, S)
    with S = C*H*W.  Each program reduces one row (one of R rows) into a
    single output scalar: out[r] = mean over the S flattened elements + mean.
    out has shape (R,).  Fixed grid of 256 programs looping over rows.
    """
    pid = tl.program_id(0)
    NP = tl.num_programs(0)

    mean_val = tl.load(mean_ptr)
    inv = 1.0 / S.to(tl.float32)

    for r in range(pid, R, NP):
        base = r * S
        s = tl.zeros((), dtype=tl.float32)
        for off in range(0, S, BLOCK_S):
            idx = off + tl.arange(0, BLOCK_S)
            x = tl.load(x_ptr + base + idx, mask=idx < S, other=0.0).to(tl.float32)
            s += tl.sum(x, axis=0)
        tl.store(out_ptr + r, s * inv + mean_val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        N, C, H, W = x.shape
        R = N
        S = C * H * W

        out = torch.empty((R,), dtype=x.dtype, device=x.device)
        BLOCK_S = min(triton.next_power_of_2(S), 1024)
        _flatten_mean_kernel[(256,)](
            x, out, self.mean, R, S,
            BLOCK_S=BLOCK_S,
        )
        return out
