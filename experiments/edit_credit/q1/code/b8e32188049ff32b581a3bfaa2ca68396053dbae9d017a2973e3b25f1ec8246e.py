import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(A_ptr, W_ptr, B_ptr, C_ptr,
                        M, N, K,
                        stride_am, stride_ak,
                        stride_wn, stride_wk,
                        stride_cm, stride_cn,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Compute C = A @ W^T + B where A is (M, K), W is (N, K), B is (N,).

    Each program owns a (BLOCK_M, BLOCK_N) tile of C and accumulates over K in
    BLOCK_K chunks, loading A as (BLOCK_M, BLOCK_K) and W as (BLOCK_K, BLOCK_N).
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    w_ptrs = W_ptr + (offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K * stride_ak
        w_ptrs += BLOCK_K * stride_wk

    bias = tl.load(B_ptr + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _softmax_kernel(in_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    """Row-wise softmax over the last axis.

    A fixed grid of programs is launched; each program strides through the rows
    with a step of tl.num_programs(0) so every row is processed exactly once.
    Each row is reduced over its full width (looping in BLOCK chunks) to obtain
    the max and the sum of the exponentials, then normalised.
    """
    row = tl.program_id(0)
    step = tl.num_programs(0)

    while row < n_rows:
        base = in_ptr + row * n_cols
        out_base = out_ptr + row * n_cols

        row_max = -float("inf")
        for c0 in tl.range(0, n_cols, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            mask = cols < n_cols
            vals = tl.load(base + cols, mask=mask, other=-float("inf"))
            row_max = tl.maximum(row_max, tl.max(vals))

        denom = 0.0
        for c0 in tl.range(0, n_cols, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            mask = cols < n_cols
            vals = tl.load(base + cols, mask=mask, other=-float("inf"))
            denom += tl.sum(tl.exp(vals - row_max))

        for c0 in tl.range(0, n_cols, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)
            mask = cols < n_cols
            vals = tl.load(base + cols, mask=mask, other=-float("inf"))
            out = tl.exp(vals - row_max) / denom
            tl.store(out_base + cols, out, mask=mask)

        row += step


class ModelNew(nn.Module):
    """Matmul -> dropout -> softmax, computed in Triton.

    Dropout is the identity in evaluation mode, so the numerical target is
    ``softmax(x @ W^T + b)``.  The linear projection (matmul + bias) and the
    softmax are both implemented as Triton kernels; the stored ``nn.Linear``
    parameters are used directly as the weight and bias.
    """

    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        W = self.linear.weight.contiguous()   # (N, K)
        b = self.linear.bias.contiguous()     # (N,)

        x2 = x.contiguous()
        M, K = x2.shape
        N = W.shape[0]

        # --- matmul + bias ---
        logits = torch.empty((M, N), dtype=x2.dtype, device=x2.device)
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _matmul_bias_kernel[grid](
            x2, W, b, logits,
            M, N, K,
            x2.stride(0), x2.stride(1),
            W.stride(0), W.stride(1),
            logits.stride(0), logits.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        # --- softmax over the feature axis ---
        output = torch.empty_like(logits)
        _softmax_kernel[(256,)](logits, output, M, N, BLOCK=1024)
        return output
