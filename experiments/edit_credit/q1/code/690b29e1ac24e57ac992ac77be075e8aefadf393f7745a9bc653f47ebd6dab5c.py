import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_dropout(
    X_ptr,        # (M, K) input activations, contiguous
    W_ptr,        # (N, K) linear weight, contiguous
    B_ptr,        # (N,) bias
    Mask_ptr,     # (M, N) bool dropout keep mask
    H_ptr,        # (M, N) post-dropout logits, contiguous
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INV_KEEP: tl.constexpr,
):
    # One program computes a (BLOCK_M, BLOCK_N) tile of the linear output,
    # applies dropout (scale by 1/(1-p) where kept, else 0) and writes the
    # logits.  Small tiles keep the fp32 accumulator within the Ascend
    # uniform-data (ub) budget.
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
    keep = tl.load(Mask_ptr + offs_m[:, None] * N + offs_n[None, :])
    h = tl.where(keep, logits * INV_KEEP, 0.0)
    tl.store(H_ptr + offs_m[:, None] * N + offs_n[None, :], h)


@triton.jit
def _row_softmax(
    H_ptr,        # (M, N) post-dropout logits, contiguous
    Out_ptr,      # (M, N) softmax output, contiguous
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program handles a single row: first pass finds the max, second pass
    # computes the sum of exps, third pass writes the normalised row.  The row
    # is processed in small BLOCK_N tiles so the per-program ub stays small.
    row = tl.program_id(0)
    h_base = H_ptr + row * N
    o_base = Out_ptr + row * N

    max_h = -1e30
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        h = tl.load(h_base + offs)
        max_h = tl.maximum(max_h, tl.max(h, axis=0))

    total = 0.0
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        h = tl.load(h_base + offs)
        total += tl.sum(tl.exp(h - max_h), axis=0)

    inv = 1.0 / total
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + tl.arange(0, BLOCK_N)
        h = tl.load(h_base + offs)
        out = tl.exp(h - max_h) * inv
        tl.store(o_base + offs, out.to(Out_ptr.dtype.element_ty))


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

        if self.training:
            keep = (torch.rand(M, N, device=x.device, dtype=torch.float32)
                    >= self.dropout_p)
        else:
            keep = torch.ones(M, N, device=x.device, dtype=torch.bool)

        h = torch.empty(M, N, device=x.device, dtype=x.dtype)
        out = torch.empty(M, N, device=x.device, dtype=x.dtype)

        # Small tiles keep the fp32 accumulator within the Ascend ub budget.
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _matmul_dropout[grid](
            x, w, b, keep, h,
            K=K, N=N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            INV_KEEP=1.0 / (1.0 - self.dropout_p),
            num_warps=4,
        )

        _row_softmax[(M,)](
            h, out,
            N=N,
            BLOCK_N=128,
            num_warps=4,
        )
        return out
