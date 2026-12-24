import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, in_features, half_features,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < half_features
    # first half: x[:, :half]
    a = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    # second half: x[:, half:]
    b = tl.load(x_ptr + row * in_features + half_features + cols,
                mask=mask, other=0.0)
    silu_a = a * tl.sigmoid(a)
    result = silu_a * b
    tl.store(out_ptr + row * half_features + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = x.shape[1]
        half_features = in_features // 2
        out = torch.empty((batch_size, half_features),
                          device=x.device, dtype=x.dtype)
        BLOCK = 64
        grid = (batch_size, triton.cdiv(half_features, BLOCK))
        _silu_glu_kernel[grid](x, out, in_features, half_features,
                               BLOCK=BLOCK)
        return out
