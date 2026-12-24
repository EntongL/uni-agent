import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_clamp_bias_kernel(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a_ptrs = a_ptr + offs_m[:, None] * K + (offs_k[None, :] + _ * BLOCK_K)
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & ((offs_k[None, :] + _ * BLOCK_K) < K), other=0.0)
        a = tl.maximum(a, 0.0)
        a = tl.minimum(a, 1.0)
        b_ptrs = b_ptr + (offs_k[:, None] + _ * BLOCK_K) * N + offs_n[None, :]
        b = tl.load(b_ptrs, mask=((offs_k[:, None] + _ * BLOCK_K) < K) & (offs_n[None, :] < N), other=0.0)
        if USE_DOT:
            acc += tl.dot(a, b)
        else:
            ab = a[:, :, None] * b[None, :, :]
            acc += tl.sum(ab, axis=1)

    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    c = acc + bias[None, :]
    c = tl.maximum(c, 0.0)
    c = tl.minimum(c, 1.0)

    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, c.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        out_dtype = x.dtype
        if out_dtype != torch.float32:
            out_dtype = w.dtype
        x = x.contiguous()
        w = w.contiguous()
        b = b.contiguous()
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=out_dtype, device=x.device)

        if out_dtype == torch.float32:
            use_dot = True
            BLOCK_M, BLOCK_N, BLOCK_K = 32, 32, 32
        else:
            use_dot = False
            BLOCK_M, BLOCK_N, BLOCK_K = 32, 32, 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_clamp_bias_kernel[grid](
            x, w, out, b, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            USE_DOT=use_dot,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    bf = torch.randn(128, 1024, dtype=torch.bfloat16)
    model = ModelNew(1024, 512).to(torch.bfloat16)
    y = model(bf)
    ref = torch.clamp(torch.clamp(bf.float(), 0, 1), 0, 1)
    ref = ref @ model.linear.weight.float().T + model.linear.bias.float()
    ref = torch.clamp(ref, 0, 1)
    print("max abs diff", (y.float() - ref).abs().max().item())
