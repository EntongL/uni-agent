import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sqrt_kernel(X, Y, n_elements, num_tiles, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_tiles_2d = num_tiles * tl.num_programs(1)
    num_iters = tl.cdiv(num_tiles_2d, tl.num_programs(0) * tl.num_programs(1))
    for i in range(num_iters):
        pid = pid_m * tl.num_programs(1) + pid_n + i * (tl.num_programs(0) * tl.num_programs(1))
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        # sigmoid(x) = 1 / (1 + exp(-x))
        sig = 1.0 / (1.0 + tl.exp(-x))
        res = tl.sqrt(sig)
        tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        num_tiles = triton.cdiv(n_elements, BLOCK_SIZE)
        if x.dim() == 1:
            x_rows = x.shape[0]
            x_cols = 1
        else:
            x_rows = x.shape[0]
            x_cols = x.numel() // x_rows
        g0 = min(x_rows, 8)
        g1 = max(1, x_cols // g0)
        grid = (g0, g1)
        _sigmoid_sqrt_kernel[grid](x, out, n_elements, num_tiles, BLOCK_SIZE=BLOCK_SIZE)
        return out
