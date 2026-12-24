import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _siglin_bias_fused(x_ptr, w_ptr, bl_ptr, bias_ptr, out_ptr,
                       N: tl.constexpr, B: tl.constexpr, NUM: tl.constexpr):
    # out[m, n] = sigmoid(x)[m,:] @ w[n,:]^T + linbias[n] + bias[n]
    # single fused launch: one program loops over all output rows with vectorized dot
    p = tl.program_id(0)
    offs_n = tl.arange(0, N)
    nb = tl.arange(0, B)
    lin = tl.load(bl_ptr + offs_n)
    bias = tl.load(bias_ptr + offs_n)
    for i in range(0, NUM, tl.num_programs(0)):
        m = p + i
        sm = tl.load(x_ptr + m * N + nb)
        act = tl.sigmoid(sm)
        w = tl.load(w_ptr + offs_n[:, None] * N + nb[None, :])
        o = tl.dot(act, w) + lin + bias
        tl.store(out_ptr + m * N + offs_n, o)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._n = input_size
        self._b = triton.next_power_of_2(input_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self._n
        B = self._b
        w = self.linear.weight.contiguous()
        bl = self.linear.bias
        if bl is None:
            bl = torch.zeros(N, dtype=x.dtype, device=x.device)
        bias = self.bias
        out = torch.empty_like(x)
        _siglin_bias_fused[(1, 1, 1)](
            x, w, bl, bias, out,
            N=N, B=B, NUM=M,
            num_warps=1,
        )
        return out
