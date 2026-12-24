import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    out_ptr,
    eps,
    norm_dim,
    BLOCK_N: tl.constexpr,
):
    # one program handles one normalized row of length norm_dim
    row = tl.program_id(0)
    base = row * norm_dim

    # pass 1: accumulate sum of squares over the whole normalized row
    ssq = 0.0
    for off in tl.range(0, norm_dim, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < norm_dim
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
        ssq += tl.sum(x * x)

    inv = 1.0 / tl.sqrt(ssq / norm_dim + eps)

    # pass 2: rescale and store
    for off in tl.range(0, norm_dim, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < norm_dim
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
        y = x * inv
        tl.store(out_ptr + base + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            self.normalized_shape = tuple(normalized_shape)
        else:
            self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.norm_dim = int(torch.tensor(self.normalized_shape).prod().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        norm_dim = self.norm_dim
        n_rows = x.numel() // norm_dim
        x2 = x.reshape(n_rows, norm_dim)
        out = torch.empty_like(x2)
        grid = (n_rows,)
        _rmsnorm_kernel[grid](
            x2,
            out,
            self.eps,
            norm_dim,
            BLOCK_N=128,
            num_warps=4,
        )
        return out.reshape(shape)
