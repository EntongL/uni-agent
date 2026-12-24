import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if HAS_BIAS:
        bias = tl.load(C_ptr + offs_n, mask=mask_n, other=0.0)
        acc = acc + bias[None, :]

    acc = acc.to(A_ptr.dtype.element_ty)
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _layer_norm_kernel(
    X_ptr,
    M, N,
    stride_xm, stride_xn,
    BLOCK_N: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(X_ptr + row * stride_xm + offs * stride_xn, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + EPS)

    y = xc * rstd
    tl.store(X_ptr + row * stride_xm + offs * stride_xn, y.to(X_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def _forward_layer(self, x, layer):
        weight = layer.weight
        bias = layer.bias
        M, K = x.shape
        N = weight.shape[0]
        x2d = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        if bias is not None:
            # matmul + bias fused
            BLOCK_M = min(128, max(16, triton.next_power_of_2(M)))
            BLOCK_N = min(64, max(16, triton.next_power_of_2(N)))
            BLOCK_K = min(32, max(16, triton.next_power_of_2(K)))
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _matmul_kernel[grid](
                x2d, weight, out,
                M, N, K,
                x2d.stride(0), x2d.stride(1),
                weight.stride(0), weight.stride(1),
                out.stride(0), out.stride(1),
                HAS_BIAS=True,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
        else:
            out = x2d @ weight
        # in-place LayerNorm over the feature axis
        BLOCK_N = triton.next_power_of_2(N)
        _layer_norm_kernel[(M,)](
            out, M, N,
            out.stride(0), out.stride(1),
            BLOCK_N=BLOCK_N, EPS=1e-5,
        )
        return out


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
