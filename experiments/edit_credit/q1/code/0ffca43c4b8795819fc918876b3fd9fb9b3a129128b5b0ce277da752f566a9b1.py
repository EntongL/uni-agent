import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_dot_bias_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N,
                          BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)

    sw = tl.where(w > 0, 1.0, tl.where(w < 0, -1.0, 0.0))
    sb = tl.where(b > 0, 1.0, tl.where(b < 0, -1.0, 0.0))

    prod = tl.where(mask, x * sw, 0.0)
    dot = tl.sum(prod, axis=0)

    res = tl.where(mask, dot + sb, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.param_dict = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(input_size, requires_grad=True)),
                "bias": nn.Parameter(torch.randn(input_size, requires_grad=True)),
            }
        )

    def forward(self, x):
        weight = self.param_dict["weight"]
        bias = self.param_dict["bias"]
        N = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _sign_dot_bias_kernel[(1,)](
            x_flat, weight, bias, out, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape)
