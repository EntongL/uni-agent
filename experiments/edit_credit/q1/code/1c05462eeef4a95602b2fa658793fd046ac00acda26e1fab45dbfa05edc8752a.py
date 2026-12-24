import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    R, M,
    BLOCK_M: tl.constexpr,
):
    """Reduce the innermost (flattened) dim of an (R, M) tensor.

    x is a contiguous 4D tensor (N, C, H, W) viewed as (R, M) where
    R = N and M = C*H*W.  out has shape (R,): the mean over dim 1 of the
    flattened tensor plus a scalar.  Fixed grid of 256 programs.
    """
    pid = tl.program_id(0)
    NP = tl.num_programs(0)

    mean_val = tl.load(mean_ptr)
    inv = 1.0 / M.to(tl.float32)

    for r in range(pid, R, NP):
        m = tl.arange(0, BLOCK_M)
        mmask = m < M
        x = tl.load(x_ptr + r * M + m, mask=mmask, other=0.0)
        s = tl.sum(x, axis=0)
        val = s * inv + mean_val
        tl.store(out_ptr + r, val)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        N, C, H, W = x.shape
        R = N
        M = C * H * W

        out = torch.empty((R,), dtype=x.dtype, device=x.device)
        BLOCK_M = min(triton.next_power_of_2(M), 256)
        _flatten_mean_kernel[(256,)](
            x, out, self.mean, R, M,
            BLOCK_M=BLOCK_M,
        )
        return out
