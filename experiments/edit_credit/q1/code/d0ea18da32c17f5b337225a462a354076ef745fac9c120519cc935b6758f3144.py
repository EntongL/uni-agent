import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr,
                N, H, H2,
                BLOCK_SIZE: tl.constexpr):
    # x shape (N, H); out shape (N, H2); H2 = H // 2
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK_SIZE)
    m = off < H2
    base = x_ptr + row * H
    a = tl.load(base + off, mask=m)
    b = tl.load(base + H2 + off, mask=m)
    y = a * tl.sigmoid(b)
    tl.store(out_ptr + row * H2 + off, y, mask=m)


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
        x = x.contiguous()
        shape = x.shape
        N = x.numel() // shape[-1]
        H = shape[-1]
        H2 = H // 2
        out = torch.empty(shape[0], H2, device=x.device, dtype=x.dtype)
        _glu_kernel[(N,)](x, out, N, H, H2, BLOCK_SIZE=triton.next_power_of_2(H2))
        return out
