import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_add_kernel(
    X_ptr,
    Mean_ptr,
    Out_ptr,
    N, C, M,
    TILE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // M
    m = pid % M

    offs = tl.arange(0, TILE_M)
    mask = offs < M
    base = X_ptr + n * C * M
    acc = tl.zeros([TILE_M], dtype=tl.float32)
    for c in range(C):
        x = tl.load(base + c * M + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x
    mean = acc / C
    mean_val = tl.load(Mean_ptr).to(tl.float32)
    out = mean + mean_val
    tl.store(Out_ptr + n * M + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        # x: (N, C, H, W)
        N, C, H, W = x.shape
        M = H * W
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)

        TILE_M = 128
        grid = (N * M,)
        _flatten_mean_add_kernel[grid](
            x,
            self.mean,
            out,
            N, C, M,
            TILE_M=TILE_M,
        )
        return out
