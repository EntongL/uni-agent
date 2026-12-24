import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dual_gemm_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    a_ptr, c_ptr,
    B, IF1, IF2, OF,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # a[b, o] = sum_k x1[b,k]*w1[o,k] + b1[o]   (Linear1)
    # c[b, o] = sum_k x2[b,k]*w2[o,k] + b2[o]   (Linear2)
    # Each program computes a BMxBN tile of BOTH a and c.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k1 = tl.arange(0, BK)
    offs_k2 = tl.arange(0, BK)

    mask_m = offs_m < B
    mask_n = offs_n < OF

    # --- GEMM1: a ---
    x1_ptrs = x1_ptr + offs_m[:, None] * IF1 + offs_k1[None, :]
    # w1 is [OF, IF1]; need w1T[k, n] = w1[n, k]
    w1_ptrs = w1_ptr + offs_n[None, :] * IF1 + offs_k1[:, None]
    acc_a = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)
    for _k in range(0, IF1, BK):
        km1 = (_k + offs_k1) < IF1
        xt = tl.load(x1_ptrs, mask=mask_m[:, None] & km1[None, :], other=0.0)
        wt = tl.load(w1_ptrs, mask=mask_n[None, :] & km1[:, None], other=0.0)
        acc_a += tl.dot(xt, wt)
        x1_ptrs += BK
        w1_ptrs += BK

    bias1 = tl.load(b1_ptr + offs_n, mask=mask_n, other=0.0)
    acc_a = acc_a + bias1[None, :]
    a_ptrs = a_ptr + offs_m[:, None] * OF + offs_n[None, :]
    tl.store(a_ptrs, acc_a, mask=mask_m[:, None] & mask_n[None, :])

    # --- GEMM2: c ---
    x2_ptrs = x2_ptr + offs_m[:, None] * IF2 + offs_k2[None, :]
    w2_ptrs = w2_ptr + offs_n[None, :] * IF2 + offs_k2[:, None]
    acc_c = tl.zeros((BM, BN), dtype=x2_ptr.dtype.element_ty)
    for _k in range(0, IF2, BK):
        km2 = (_k + offs_k2) < IF2
        xt2 = tl.load(x2_ptrs, mask=mask_m[:, None] & km2[None, :], other=0.0)
        wt2 = tl.load(w2_ptrs, mask=mask_n[None, :] & km2[:, None], other=0.0)
        acc_c += tl.dot(xt2, wt2)
        x2_ptrs += BK
        w2_ptrs += BK

    bias2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0)
    acc_c = acc_c + bias2[None, :]
    c_ptrs = c_ptr + offs_m[:, None] * OF + offs_n[None, :]
    tl.store(c_ptrs, acc_c, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _outer_relu_kernel(
    a_ptr, c_ptr, out_ptr,
    B, OF,
    BI: tl.constexpr, BJ: tl.constexpr,
):
    # out[b, i, j] = relu(a[b, i] * c[b, j])
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BI + tl.arange(0, BI)
    offs_j = pid_j * BJ + tl.arange(0, BJ)
    mask_i = offs_i < OF
    mask_j = offs_j < OF

    a_base = a_ptr + pid_b * OF
    c_base = c_ptr + pid_b * OF
    a_vec = tl.load(a_base + offs_i, mask=mask_i, other=0.0)
    c_vec = tl.load(c_base + offs_j, mask=mask_j, other=0.0)

    prod = a_vec[:, None] * c_vec[None, :]
    prod = tl.maximum(prod, 0.0)

    out_base = out_ptr + pid_b * OF * OF
    out_ptrs = out_base + offs_i[:, None] * OF + offs_j[None, :]
    tl.store(out_ptrs, prod, mask=mask_i[:, None] & mask_j[None, :])


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()
        self.in_features1 = in_features1
        self.in_features2 = in_features2
        self.out_features = out_features

    def forward(self, x1, x2):
        B1, IF1 = x1.shape
        B2, IF2 = x2.shape
        OF = self.out_features
        B = B1

        dev = x1.device
        dtype = x1.dtype

        w1 = self.conv1.weight
        b1 = self.conv1.bias
        w2 = self.conv2.weight
        b2 = self.conv2.bias

        a = torch.empty((B, OF), device=dev, dtype=dtype)
        c = torch.empty((B, OF), device=dev, dtype=dtype)

        BM = 64
        BN = 128
        BK = 64
        grid_g = (triton.cdiv(B, BM), triton.cdiv(OF, BN))
        _dual_gemm_kernel[grid_g](
            x1, x2, w1, b1, w2, b2, a, c,
            B, IF1, IF2, OF,
            BM=BM, BN=BN, BK=BK,
        )

        out = torch.empty((B, OF, OF), device=dev, dtype=dtype)
        BI = 128
        BJ = 128
        grid_o = (B, triton.cdiv(OF, BI), triton.cdiv(OF, BJ))
        _outer_relu_kernel[grid_o](
            a, c, out, B, OF,
            BI=BI, BJ=BJ,
        )

        return out
