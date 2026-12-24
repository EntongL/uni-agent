import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addmm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        # x: [M, K]
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # weight: [N, K]; we need weight.t()[k, n] = weight[n, k]
        w = tl.load(weight_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    # addmm: bias (row vector) + x @ weight.t()
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _avgpool_kernel(
    x_ptr, out_ptr,
    M, N, out_n, ratio,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_out_n = tl.cdiv(out_n, BN)
    pid_m = pid // num_out_n
    pid_n = pid % num_out_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_on = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    on_mask = offs_on < out_n

    for j in range(ratio):
        src_col = offs_on * ratio + j
        src_mask = m_mask[:, None] & (src_col < N)[None, :]
        v = tl.load(x_ptr + offs_m[:, None] * N + src_col[None, :],
                    mask=src_mask, other=0.0)
        if j == 0:
            acc = v.to(tl.float32)
        else:
            acc += v.to(tl.float32)

    acc = acc / ratio
    tl.store(out_ptr + offs_m[:, None] * out_n + offs_on[None, :],
             acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & on_mask[None, :])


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

        addmm_out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 32, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _addmm_kernel[grid](
            x, weight, bias, addmm_out, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )

        out = torch.empty((M, out_n), dtype=x.dtype, device=x.device)
        PM = 32
        PN = 32
        pgrid = (triton.cdiv(M, PM) * triton.cdiv(out_n, PN),)
        _avgpool_kernel[pgrid](
            addmm_out, out, M, N, out_n, ratio,
            BM=PM, BN=PN,
        )
        return out
