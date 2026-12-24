import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    X,
    Out,
    weight,
    stride_row,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * stride_row + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(Out + row * stride_row + cols, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        if isinstance(normalized_shape, (tuple, list)):
            self.feature_dim = int(normalized_shape[-1])
        else:
            self.feature_dim = int(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = self.feature_dim
        shape = x.shape
        x2 = x.reshape(-1, N)
        out = torch.empty_like(x2)
        weight = torch.ones(N, device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x2.shape[0],)
        _rmsnorm_kernel[grid](
            x2,
            out,
            weight,
            x2.stride(0),
            N,
            self.eps,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out.reshape(shape)
