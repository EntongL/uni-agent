import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_kernel(
    X, W, B, OUT,
    M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Linear: OUT = x @ W^T + b   (W is [N, K], X is [M, K]).
    # Accumulated in fp32 and stored fp32 so the downstream ELU/hardshrink run
    # at full precision and match the golden fp32 Linear (torch's Linear is an
    # fp32 op on these inputs).  K uses a standard 64-wide loop (a single
    # 2048-wide dot overflows the NPU constant buffer).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b_vals = tl.load(B + offs_n)
    acc = acc + b_vals[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


@triton.jit
def _hardshrink_kernel(
    IN, OUT,
    total,
    LAMBDA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Elementwise hardshrink (lambda = 0.5): v if |v| > LAMBDA else 0.
    # Applied to the fp32 output of torch's F.elu so the ELU step is computed
    # with torch's exact ELU op and only the (discontinuous) hardshrink is
    # fused here.  fp32 in, fp32 out.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    v = tl.load(IN + offs, mask=mask)
    r = tl.where(tl.abs(v) > LAMBDA, v, 0.0)
    tl.store(OUT + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias

        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        dt = x.dtype

        # Stage 1: faithful Linear (fp32) into a contiguous fp32 buffer.
        lin = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_bias_kernel[grid](
            x, weight, bias, lin, M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        # Stage 2: torch's exact ELU op on the fp32 Linear output (fp32).
        elu = F.elu(lin, inplace=False)

        # Stage 3: Triton hardshrink (lambda = 0.5), fp32 in/out.
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        total = M * N
        BLOCK = 1024
        _hardshrink_kernel[(triton.cdiv(total, BLOCK),)](
            elu, out, total, LAMBDA=0.5, BLOCK=BLOCK,
        )

        # Return in the input dtype (fp32 for this reference's get_inputs),
        # which also matches the golden nn.Linear dtype.
        return out.to(dt)
