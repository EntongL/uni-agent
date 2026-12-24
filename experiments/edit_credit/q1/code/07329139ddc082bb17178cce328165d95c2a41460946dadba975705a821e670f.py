import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772840177697
    beta = -1.7527862044197523318549583
    for start in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.where(x > 0, scale * x, scale * (tl.exp(x) - 1.0))
        tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _matmul_bias_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _hardswish_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        hardsig = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
        y = x * hardsig
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.selu = nn.SELU()
        # Replicate the reference's nn.Linear parameter initialization exactly
        # (kaiming_uniform_ on weight, then uniform_ on bias) so that, given the
        # same global RNG state, our parameters match the reference's.
        weight = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(weight, a=5 ** 0.5)
        bias = torch.empty(out_features)
        fan_in = in_features
        bound = 1.0 / (fan_in ** 0.5)
        nn.init.uniform_(bias, -bound, bound)
        self.register_parameter("trilinear_weight", nn.Parameter(weight))
        self.register_parameter("trilinear_bias", nn.Parameter(bias))

    def forward(self, x):
        x = x.contiguous().to(torch.float32)
        M, K = x.shape
        N = self.trilinear_weight.shape[0]

        weight = self.trilinear_weight.contiguous()
        bias = self.trilinear_bias.contiguous()

        # 1) SELU
        selu_out = torch.empty_like(x)
        n_selu = M * K
        _selu_kernel[(256,)](x, selu_out, n_selu, BLOCK=1024, num_warps=4)

        # 2) Linear: y = selu_out @ weight^T + bias
        out = torch.empty(M, N, dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid_mm = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _matmul_bias_kernel[grid_mm](
            selu_out, weight, bias, out,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        # 3) hard_swish
        out = out.contiguous()
        n_out = M * N
        _hardswish_kernel[(256,)](out, out, n_out, BLOCK=1024, num_warps=4)

        return out
