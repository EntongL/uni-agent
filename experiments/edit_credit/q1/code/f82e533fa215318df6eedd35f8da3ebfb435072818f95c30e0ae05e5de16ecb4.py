import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_matmul_ln_kernel(
    A_ptr, B_ptr, C_ptr, Y_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_ym, stride_yn,
    HAS_BIAS: tl.constexpr,
    LN_N: tl.constexpr,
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
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if HAS_BIAS:
        bias = tl.load(C_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    mean = tl.sum(acc, axis=0) / LN_N
    xc = acc - mean[None, :]
    var = tl.sum(xc * xc, axis=0) / LN_N
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    y = (xc * rstd[None, :]).to(Y_ptr.dtype.element_ty)

    y_ptrs = Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, y, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        # ---- DEBUG: only layer 0, dump intermediate values ----
        layer = list(self.layers.values())[0]
        weight = layer.weight
        bias = layer.bias
        x = x.contiguous()
        M, K = x.shape
        N = weight.shape[0]

        ref_linear = torch.nn.functional.linear(x, weight, bias)
        ref_ln = F.layer_norm(ref_linear, (N,))

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_matmul_ln_kernel[grid](
            x, weight, bias, y,
            M, N, K,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=True, LN_N=N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        print("=== DEBUG DUMP (layer 0) ===", flush=True)
        print("x shape", tuple(x.shape), "weight", tuple(weight.shape), "N", N, flush=True)
        print("ref_linear[0,0:6]   ", ref_linear[0, 0:6].tolist(), flush=True)
        print("ref_linear[1,0:6]   ", ref_linear[1, 0:6].tolist(), flush=True)
        print("ref_ln[0,0:6]       ", ref_ln[0, 0:6].tolist(), flush=True)
        print("ref_ln[1,0:6]       ", ref_ln[1, 0:6].tolist(), flush=True)
        print("y_ln[0,0:6]         ", y[0, 0:6].tolist(), flush=True)
        print("y_ln[1,0:6]         ", y[1, 0:6].tolist(), flush=True)
        print("x[0,0:6]            ", x[0, 0:6].tolist(), flush=True)
        print("weight[0,0:6]       ", weight[0, 0:6].tolist(), flush=True)
        print("bias[0:6]           ", bias[0:6].tolist(), flush=True)
        print("x.stride", x.stride(), "weight.stride", weight.stride(), flush=True)
        print("max|ref_ln - y|     ", (ref_ln - y).abs().max().item(), flush=True)
        print("=== END DEBUG ===", flush=True)
        return y


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
