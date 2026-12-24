import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    M,
    K: tl.constexpr, N: tl.constexpr, out_n: tl.constexpr, ratio: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid // out_n
    pid_on = pid % out_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    # columns of the pre-pool matrix that feed output column pid_on
    offs_n = pid_on * ratio + tl.arange(0, ratio)

    # out[m, pid_on] = mean over the ratio columns of (x @ weight.T + bias)
    # x: (M, K), weight: (N, K)  =>  x @ weight.T has shape (M, N)
    # dot(xT (BK,BM), w (N,BK)) -> (BM, N)
    acc = tl.zeros((BM, ratio), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        xT = tl.load(x_ptr + offs_k[:, None] * M + offs_m[None, :],
                     mask=m_mask[None, :], other=0.0)
        w = tl.load(weight_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(xT, w)

    bias = tl.load(bias_ptr + offs_n)
    acc = acc + bias[None, :]
    val = (tl.sum(acc, axis=1) / ratio).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m * out_n + pid_on, val, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pool_kernel_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pool_kernel_size = pool_kernel_size
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x, mat):
        M, K = x.shape
        N = self.hidden_size
        out_n = self.output_size
        ratio = K // out_n

        x = x.contiguous()
        weight = self.weight.contiguous()
        bias = self.bias.contiguous()

        out = torch.empty((M, out_n), dtype=x.dtype, device=x.device)

        BM, BK = 32, 32
        grid = (triton.cdiv(M, BM) * out_n,)
        _addmm_avgpool_kernel[grid](
            x, weight, bias, out, M,
            K=K, N=N, out_n=out_n, ratio=ratio,
            BM=BM, BK=BK,
        )
        return out
