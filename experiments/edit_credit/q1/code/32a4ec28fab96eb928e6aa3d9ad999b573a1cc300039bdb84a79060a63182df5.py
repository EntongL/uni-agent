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
    col_stride,
    R,
    C,
    eps,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one row (one RMSNorm group over the last dim C).
    row = tl.program_id(0)
    if row >= R:
        return
    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C
    offs = row * row_stride + cols * col_stride
    x = tl.load(X + offs, mask=cmask, other=0.0).to(tl.float32)
    var = tl.sum(x * x) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + cols, mask=cmask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(Out + offs, y.to(Out.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.eps = eps
        if isinstance(normalized_shape, (tuple, list)):
            self.cols = int(normalized_shape[-1])
        else:
            self.cols = int(normalized_shape)
        # Learnable per-feature weight, mirroring nn.RMSNorm (default ones).
        self.weight = nn.Parameter(torch.ones(self.cols))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = self.cols
        shape = x.shape
        x2 = x.reshape(-1, C)
        R = x2.shape[0]
        out = torch.empty_like(x2)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (R,)
        _rmsnorm_kernel[grid](
            x2,
            out,
            self.weight,
            x2.stride(0),
            x2.stride(1),
            R,
            C,
            self.eps,
            BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out.reshape(shape)
