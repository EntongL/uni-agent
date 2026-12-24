import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_einsum_relu_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    out_ptr,
    B, IF1, IF2, OF,
    BI: tl.constexpr, BJ: tl.constexpr, BK1: tl.constexpr, BK2: tl.constexpr,
):
    # a[b, i] = sum_k x1[b, k] * w1[i, k] + b1[i]
    # c[b, j] = sum_k x2[b, k] * w2[j, k] + b2[j]
    # out[b, i, j] = relu(a[b, i] * c[b, j])
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BI + tl.arange(0, BI)
    offs_j = pid_j * BJ + tl.arange(0, BJ)
    mask_i = offs_i < OF
    mask_j = offs_j < OF

    # ---- compute a_vals[BI] = x1[b,:] . W1[offs_i, :] + b1[offs_i] ----
    acc_a = tl.zeros((BI,), dtype=x1_ptr.dtype.element_ty)
    offs_k1 = tl.arange(0, BK1)
    x1_row_base = x1_ptr + pid_b * IF1
    w1_base = w1_ptr + offs_i[:, None] * IF1  # [BI, 1] * IF1
    for _k1 in range(0, IF1, BK1):
        k1_mask = (offs_k1 + _k1) < IF1
        x1_vec = tl.load(x1_row_base + (_k1 + offs_k1), mask=k1_mask, other=0.0)  # [BK1]
        w1_tile = tl.load(w1_base + (_k1 + offs_k1)[None, :],
                          mask=mask_i[:, None] & k1_mask[None, :], other=0.0)  # [BI, BK1]
        acc_a += tl.sum(w1_tile * x1_vec[None, :], axis=1)  # [BI]

    bias1 = tl.load(b1_ptr + offs_i, mask=mask_i, other=0.0)
    a_vals = acc_a + bias1  # [BI]

    # ---- compute c_vals[BJ] = x2[b,:] . W2[offs_j, :] + b2[offs_j] ----
    acc_c = tl.zeros((BJ,), dtype=x2_ptr.dtype.element_ty)
    offs_k2 = tl.arange(0, BK2)
    x2_row_base = x2_ptr + pid_b * IF2
    w2_base = w2_ptr + offs_j[:, None] * IF2
    for _k2 in range(0, IF2, BK2):
        k2_mask = (offs_k2 + _k2) < IF2
        x2_vec = tl.load(x2_row_base + (_k2 + offs_k2), mask=k2_mask, other=0.0)  # [BK2]
        w2_tile = tl.load(w2_base + (_k2 + offs_k2)[None, :],
                          mask=mask_j[:, None] & k2_mask[None, :], other=0.0)  # [BJ, BK2]
        acc_c += tl.sum(w2_tile * x2_vec[None, :], axis=1)  # [BJ]

    bias2 = tl.load(b2_ptr + offs_j, mask=mask_j, other=0.0)
    c_vals = acc_c + bias2  # [BJ]

    # ---- outer product + relu ----
    prod = a_vals[:, None] * c_vals[None, :]  # [BI, BJ]
    prod = tl.maximum(prod, 0.0)

    out_base = out_ptr + pid_b * OF * OF
    out_ptrs = out_base + offs_i[:, None] * OF + offs_j[None, :]
    out_mask = mask_i[:, None] & mask_j[None, :]
    tl.store(out_ptrs, prod, mask=out_mask)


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

        w1 = self.conv1.weight  # [OF, IF1]
        b1 = self.conv1.bias    # [OF]
        w2 = self.conv2.weight  # [OF, IF2]
        b2 = self.conv2.bias    # [OF]

        out = torch.empty((B, OF, OF), device=dev, dtype=dtype)

        BI = 64
        BJ = 64
        BK1 = 64
        BK2 = 64
        grid = (B, triton.cdiv(OF, BI), triton.cdiv(OF, BJ))
        _fused_linear_einsum_relu_kernel[grid](
            x1, x2, w1, b1, w2, b2, out,
            B, IF1, IF2, OF,
            BI=BI, BJ=BJ, BK1=BK1, BK2=BK2,
        )

        return out
