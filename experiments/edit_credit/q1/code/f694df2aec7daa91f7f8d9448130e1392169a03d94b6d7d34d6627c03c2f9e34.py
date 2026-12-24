import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_cat_linear_kernel(
    x1_ptr,
    x2_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    n1,
    n2,
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    has_bias: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Each program computes a tile of output rows.
    # Row r (0..n1*n2-1) corresponds to grid index:
    #   i = r // n2   (index into x1)
    #   j = r %  n2   (index into x2)
    # combined row = [x1[i], x2[j]]
    pid = tl.program_id(0)

    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < (n1 * n2)

    i_idx = offs_m // n2
    j_idx = offs_m % n2

    x1v = tl.load(x1_ptr + i_idx, mask=m_mask, other=0.0)
    x2v = tl.load(x2_ptr + j_idx, mask=m_mask, other=0.0)

    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < out_features

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in tl.static_range(in_features):
        wk = tl.load(w_ptr + k * out_features + offs_n, mask=n_mask, other=0.0)
        if k == 0:
            xv = x1v
        else:
            xv = x2v
        acc += xv[:, None] * wk[None, :]

    if has_bias:
        bv = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
        acc += bv[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias_bool)
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool

    def forward(self, x1, x2):
        # Build combined_grid via Triton kernel: [n1*n2, in_features]
        n1 = x1.shape[0]
        n2 = x2.shape[0]
        rows = n1 * n2
        combined = torch.empty((rows, self.in_features), dtype=x1.dtype, device=x1.device)

        BLOCK_M = 32
        grid = (triton.cdiv(rows, BLOCK_M),)
        _build_combined_kernel[grid](
            x1, x2, combined,
            n1, n2,
            in_features=self.in_features,
            BLOCK_M=BLOCK_M,
        )

        # Linear via Triton matmul kernel
        out = torch.empty((rows, self.out_features), dtype=x1.dtype, device=x1.device)
        BLOCK_N = triton.next_power_of_2(self.out_features)
        BLOCK_K = triton.next_power_of_2(self.in_features)
        BLOCK_M2 = 16
        grid2 = (triton.cdiv(rows, BLOCK_M2),)
        _linear_kernel[grid2](
            combined,
            self.linear.weight,
            self.linear.bias if self.bias_bool else combined,
            out,
            rows,
            self.in_features,
            self.out_features,
            has_bias=self.bias_bool,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            BLOCK_M=BLOCK_M2,
        )
        return out


@triton.jit
def _build_combined_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    n1,
    n2,
    in_features: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < (n1 * n2)
    i_idx = offs_m // n2
    j_idx = offs_m % n2
    x1v = tl.load(x1_ptr + i_idx, mask=m_mask, other=0.0)
    x2v = tl.load(x2_ptr + j_idx, mask=m_mask, other=0.0)
    for k in tl.static_range(in_features):
        if k == 0:
            v = x1v
        else:
            v = x2v
        tl.store(out_ptr + offs_m * in_features + k, v, mask=m_mask)


@triton.jit
def _linear_kernel(
    a_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    rows,
    in_features,
    out_features,
    has_bias: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < rows
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < out_features
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < in_features

    a_ptrs = a_ptr + offs_m[:, None] * in_features + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] * out_features + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.static_range(1):
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, w, acc)

    if has_bias:
        bv = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
        acc += bv[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])
