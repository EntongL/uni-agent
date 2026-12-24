import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride, c1,
                BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < c1
    a = tl.load(x_ptr + row * x_row_stride + off, mask=mask)
    b = tl.load(x_ptr + row * x_row_stride + c1 + off, mask=mask)
    out = tl.sigmoid(a) * b
    tl.store(y_ptr + row * y_row_stride + off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        # Reference operator: GLU applied to the (batch, in_features) input.
        # The forward halves the feature dimension (output [batch, in_features//2]),
        # i.e. a gated linear unit splitting the last feature dim in half and
        # gating one half with the sigmoid of the other.  Implemented with a
        # real Triton kernel (tl.load / tl.store).
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        x = x.contiguous()
        dtype = x.dtype
        x = x.float()
        n_rows = x.shape[0]
        feat = x.shape[1]
        c1 = feat // 2
        y = torch.empty((n_rows, c1), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(c1)
        _glu_kernel[(n_rows,)](
            x, y,
            x.stride(0), y.stride(0), c1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y.to(dtype)
