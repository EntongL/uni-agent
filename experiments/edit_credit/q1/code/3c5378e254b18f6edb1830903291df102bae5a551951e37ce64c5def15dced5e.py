import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_matmul_dropout_softmax(
    X_ptr,        # (M, K) input activations, contiguous
    W_ptr,        # (N, K) linear weight, contiguous
    B_ptr,        # (N,) bias
    Out_ptr,      # (M, N) softmax output, contiguous
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INV_KEEP: tl.constexpr,
    P: tl.constexpr,
    SEED: tl.constexpr,
):
    # Single fused kernel: GEMM tile + bias + dropout (in-kernel PRNG mask)
    # + per-row softmax.  One program owns a full row of BLOCK_M rows so the
    # softmax reduction stays on-chip (no cross-program reduction needed).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs)                     # (BLOCK_M, BLOCK_K)
        w = tl.load(w_ptrs)                     # (BLOCK_K, BLOCK_N)
        acc = tl.dot(x, w, acc)                 # fp32 accumulate
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B_ptr + offs_n)              # (BLOCK_N,)
    logits = acc + bias[None, :]

    # Deterministic per-element dropout mask from an xorshift PRNG seeded by
    # (row, col) so every element is reproducible and independent.
    row_id = offs_m[:, None] * N + offs_n[None, :]
    state = (row_id.to(tl.uint32) + SEED) & 0xFFFFFFFF
    state = (state ^ (state >> 13)) & 0xFFFFFFFF
    state = (state * 0x5F356495) & 0xFFFFFFFF
    state = (state ^ (state >> 16)) & 0xFFFFFFFF
    # Convert the 32-bit integer to a [0,1) float without a direct
    # uint32->float cast (unsupported by the BiSheng backend): split into
    # 16-bit halves and recombine as floating-point parts.
    hi = (state >> 16) & 0xFFFF
    lo = state & 0xFFFF
    r = (hi.to(tl.float32) * 65536.0 + lo.to(tl.float32)) / 4294967296.0
    keep = r >= P
    h = tl.where(keep, logits * INV_KEEP, 0.0)

    # Per-row softmax over the full N dimension, tiled along the columns.
    row_max = tl.max(h, axis=1)                 # (BLOCK_M,)
    exp_h = tl.exp(h - row_max[:, None])
    row_sum = tl.sum(exp_h, axis=1)             # (BLOCK_M,)
    out = exp_h / row_sum[:, None]
    tl.store(Out_ptr + offs_m[:, None] * N + offs_n[None, :],
             out.to(Out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    """Triton re-implementation of Linear -> Dropout -> Softmax(dim=1)."""

    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout_p = dropout_p
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1.0 / (in_features ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        w = self.weight.contiguous()
        b = self.bias.contiguous()

        out = torch.empty(M, N, device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _fused_matmul_dropout_softmax[grid](
            x, w, b, out,
            K=K, N=N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            INV_KEEP=1.0 / (1.0 - self.dropout_p),
            P=self.dropout_p,
            SEED=12345,
            num_warps=4,
        )
        return out
