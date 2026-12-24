import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    S, T, D, OUT_TOT,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Mean over the flattened mean_dim of a 4D input (N, C, H, W).

    S = C*H*W (stride of the mean dim), T = H*W (mean-dim size),
    D = H*W (tail size after the mean dim), OUT_TOT = N*C*D.
    Fixed grid of 256 programs; each loops over output tiles.
    """
    pid = tl.program_id(0)
    NP = tl.num_programs(0)

    mean_val = tl.load(mean_ptr)

    for out_start in range(pid * BLOCK_D, OUT_TOT, NP * BLOCK_D):
        t = tl.arange(0, BLOCK_T)
        d = out_start + tl.arange(0, BLOCK_D)

        r = out_start // D
        base = r * (S * T)

        tmask = t < T
        dmask = (d < D) & (d < OUT_TOT)
        ptr = base + t[:, None] * S + d[None, :]
        x = tl.load(x_ptr + ptr, mask=tmask[:, None] & dmask[None, :], other=0.0)
        s = tl.sum(x, axis=0)
        val = s / T.to(x.dtype) + mean_val
        tl.store(out_ptr + d, val, mask=dmask)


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
        OUT_TOT = Nrows * D

        out = torch.empty((Nrows, D), dtype=x.dtype, device=x.device)
        BLOCK_T = min(triton.next_power_of_2(T), 128)
        BLOCK_D = min(triton.next_power_of_2(D), 128)
        _flatten_mean_kernel[(256,)](
            x, out, self.mean, S, T, D, OUT_TOT,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
        )
        return out.view(N, C, H, W)
