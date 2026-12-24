import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_identity_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // N
    col = pid % N
    x = tl.load(x_ptr + row * N + col)
    y = tl.exp(x) - 1.0
    tl.store(out_ptr + row * N + col, y)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = self.input_shape[0], self.input_shape[1]
        out = torch.empty_like(x)
        grid = (M * N,)
        _expm1_identity_kernel[grid](x, out, M, N, BLOCK=1)
        return out
