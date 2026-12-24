import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    S, T, D,
):
    """Mean over the flattened mean_dim of a 4D input (N, C, H, W).

    S = C*H*W (stride of the mean dim), T = H*W (mean-dim size),
    D = H*W (tail size after the mean dim).  out has shape (N*C, D).
    Each program reduces one output element with a scalar inner loop.
    """
    pid = tl.program_id(0)
    r = pid // D
    d = pid % D

    base = r * (S * T) + d
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for t in range(0, T):
        acc += tl.load(x_ptr + base + t * S)
    val = acc / T.to(x_ptr.dtype.element_ty)
    val = val + tl.load(mean_ptr)
    tl.store(out_ptr + pid, val)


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
        _flatten_mean_kernel[(Nrows * D,)](
            x, out, self.mean, S, T, D,
        )
        return out.view(N, C, H, W)
