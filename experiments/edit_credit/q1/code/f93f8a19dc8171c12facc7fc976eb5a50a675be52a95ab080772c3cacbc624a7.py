import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_pow_kernel(
    x_ptr, W_ptr, b_ptr, y_ptr,
    M, N, K, exponent,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K]; row n, col k -> W[n*K + k]; tile [BLOCK_K, BLOCK_N]
    w_ptrs = W_ptr + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_SIZE_K
        w_ptrs += BLOCK_SIZE_K

    # bias
    b_val = tl.load(b_ptr + offs_n)
    acc += b_val[None, :]

    # epilogue: tanh(x) ** exponent
    ep = tl.exp(acc)
    em = tl.exp(-acc)
    t = (ep - em) / (ep + em)
    # pow(t, exponent) = exp(exponent * log(t)); t in (-1,1)\{0}, log(t) <= 0, result in (0, 1]
    acc = tl.exp(exponent * tl.log(t))

    out_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        # initialize like nn.Linear
        a = (1.0 / in_features) ** 0.5
        self.weight.data.uniform_(-a, a)
        self.bias.data.uniform_(-a, a)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        # nn.Linear + tanh + float-power on a fp32 linear path yields fp32 output.
        y = torch.empty((M, N), device=x.device, dtype=torch.float32)

        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        _linear_tanh_pow_kernel[grid](
            x, self.weight, self.bias, y,
            M, N, K, float(self.exponent),
            BLOCK_SIZE_M=64,
            BLOCK_SIZE_N=64,
            BLOCK_SIZE_K=64,
        )
        return y
