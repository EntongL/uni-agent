import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    M, out_n,
    K: tl.constexpr, N: tl.constexpr, ratio: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_out_n = tl.cdiv(out_n, BN)
    pid_m = pid // num_out_n
    pid_on = pid % num_out_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    acc_full = tl.zeros((BM, K), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        w = tl.load(weight_ptr + offs_k[:, None] * K + tl.arange(0, K)[None, :],
                    other=0.0)
        acc_full += tl.dot(x, w)

    bias = tl.load(bias_ptr + tl.arange(0, N), other=0.0)
    acc_full = acc_full + bias[None, :]

    for on in tl.static_range(BN):
        col = (pid_on * BN + on) * ratio + tl.arange(0, ratio)
        s = tl.sum(acc_full[:, col[None, :]], axis=1) / ratio
        val = s.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs_m * out_n + (pid_on * BN + on), val,
                 mask=m_mask)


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

        BM, BK, BN = 32, 32, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(out_n, BN),)
        _addmm_avgpool_kernel[grid](
            x, weight, bias, out, M, out_n,
            K=K, N=N, ratio=ratio,
            BM=BM, BK=BK, BN=BN,
        )
        return out
