import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    X,
    Out,
    weight,
    row_stride,
    N,
    eps,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < N
    x = tl.load(X + cols, mask=cmask, other=0.0).to(tl.float32)
    var = tl.sum(x * x) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + (cols % N), mask=cmask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(Out + cols, y.to(Out.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        if isinstance(normalized_shape, (tuple, list)):
            self.N = int(normalized_shape[0]) * int(normalized_shape[1])
            self.C = int(normalized_shape[1])
        else:
            self.N = int(normalized_shape)
            self.C = int(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = self.N
        C = self.C
        shape = x.shape
        x2 = x.reshape(-1, N)
        out = torch.empty_like(x2)
        weight = torch.ones(C, device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(N)
        grid = ((N + BLOCK_C - 1) // BLOCK_C,)
        _rmsnorm_kernel[grid](
            x2,
            out,
            weight,
            x2.stride(0),
            N,
            self.eps,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out.reshape(shape)
