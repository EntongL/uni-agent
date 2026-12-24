import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    out_ptr,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    # load the full feature row
    x = tl.load(x_ptr + row * BLOCK_N + cols)
    var = tl.sum(x * x) / BLOCK_N
    inv = 1.0 / tl.sqrt(var + eps)
    y = x * inv
    tl.store(out_ptr + row * BLOCK_N + cols, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            self.normalized_shape = tuple(normalized_shape)
        else:
            self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.feature_dim = self.normalized_shape[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        feature_dim = self.feature_dim
        n_rows = x.numel() // feature_dim
        x2 = x.reshape(n_rows, feature_dim)
        out = torch.empty_like(x2)
        grid = (n_rows,)
        _rmsnorm_kernel[grid](
            x2,
            out,
            self.eps,
            BLOCK_N=feature_dim,
            num_warps=4,
        )
        return out.reshape(shape)
