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

    # addmm: acc[m, n] = sum_k x[m, k] * weight[n, k]
    acc = tl.zeros((BM, N), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        w = tl.load(weight_ptr + tl.arange(0, N)[None, :] * K + offs_k[:, None])
        acc += tl.dot(x, w)

    bias = tl.load(bias_ptr + tl.arange(0, N))
    acc = acc + bias[None, :]

    # adaptive avg pool: out[m, on] = mean of acc[m, on*ratio .. on*ratio+ratio-1]
    out_acc = tl.zeros((BM,), dtype=tl.float32)
    for on in tl.static_range(out_n):
        s = tl.zeros((BM,), dtype=tl.float32)
        for j in tl.static_range(ratio):
            s += acc[:, (pid_on + on) * ratio + j]
        out_acc = tl.where((tl.arange(0, out_n) == on), s, out_acc)

    val = (out_acc / ratio).to(out_ptr.dtype.element_ty)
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
