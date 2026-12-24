import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    S, T, N, D,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Mean over the flattened mean_dim of a 4D input (N, C, H, W).

    S = C*H*W (elements before the mean dim), T = H*W (mean-dim size),
    N = N*C (outer rows), D = H*W (tail size after the mean dim).
    out has shape (N, D).
    """
    pid = tl.program_id(0)
    r = pid // D
    d0 = pid % D

    base = r * (S * T)
    t = tl.arange(0, BLOCK_T)
    d = d0 + tl.arange(0, BLOCK_D)

    tmask = t < T
    dmask = d < D

    ptr = base + t[:, None] * D + d[None, :]
    x = tl.load(x_ptr + ptr, mask=tmask[:, None] & dmask[None, :], other=0.0)
    s = tl.sum(x, axis=0)
    mean = s / T.to(tl.float32)
    mean = mean + tl.load(mean_ptr)
    tl.store(out_ptr + r * D + d, mean, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        N, C, H, W = x.shape
        S = C * H * W
        T = H * W
        D = H * W
        Nrows = N * C

        out = torch.empty((Nrows, D), dtype=x.dtype, device=x.device)
        BLOCK_T = triton.next_power_of_2(T)
        BLOCK_D = triton.next_power_of_2(D)
        _flatten_mean_kernel[(Nrows * D,)](
            x, out, self.mean, S, T, N, D,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )
        return out.view(N, C, H, W)
