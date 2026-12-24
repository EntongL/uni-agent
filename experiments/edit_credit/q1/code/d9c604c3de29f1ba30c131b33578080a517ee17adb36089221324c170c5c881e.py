import torch
import torch.nn as nn
import triton
import triton.language as tl


input_size = 64
bias_shape = (input_size,)


@triton.jit
def _sigmoid_linear_bias_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for _k in range(0, tl.cdiv(K, BK)):
        x_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        w_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        xb = tl.load(x_ptrs, mask=x_mask, other=0.0)
        wb = tl.load(w_ptrs, mask=w_mask, other=0.0)
        s = tl.sigmoid(xb.to(tl.float32)).to(xb.dtype)
        acc += tl.dot(s, tl.trans(wb))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :].to(acc.dtype)

    o_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    o_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        xc = x.contiguous()
        M, K = xc.shape
        N = K
        dt = xc.dtype
        w = self.linear.weight.detach().to(device=xc.device, dtype=dt).contiguous()
        b = (self.linear.bias.detach() + self.bias.detach()).to(device=xc.device, dtype=dt).contiguous()
        out = torch.empty((M, N), device=xc.device, dtype=dt)
        BM = 16
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _sigmoid_linear_bias_kernel[grid](xc, w, b, out, M, K, N, BM=BM, BN=BN, BK=BK)
        return out


def get_inputs():
    return [torch.randn(16, input_size)]


def get_init_inputs():
    return [input_size, bias_shape]
