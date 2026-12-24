import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, N, HALF, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    off = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < HALF
    a = tl.load(x_ptr + row * N + off, mask=mask)
    b = tl.load(x_ptr + row * N + HALF + off, mask=mask)
    y = a * tl.sigmoid(b)
    tl.store(out_ptr + row * HALF + off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        B, F = x.shape
        HALF = F // 2
        x = x.contiguous()
        out = torch.empty((B, HALF), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(HALF)
        _glu_kernel[(B, triton.cdiv(HALF, BLOCK_SIZE))](
            x, out, F, HALF, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
