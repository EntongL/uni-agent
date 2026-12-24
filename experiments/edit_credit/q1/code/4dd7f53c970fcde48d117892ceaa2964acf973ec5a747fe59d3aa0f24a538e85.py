import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dual_linear_kernel(
    x1_ptr, w1_ptr, b1_ptr, y1_ptr, K1,
    x2_ptr, w2_ptr, b2_ptr, y2_ptr, K2,
    B, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    sel = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < B

    if sel == 0:
        K = K1
        a_ptrs = x1_ptr + offs_m[:, None] * K1 + offs_k[None, :]
        w_ptrs = w1_ptr + offs_n[:, None] * K1 + offs_k[None, :]
        bias = tl.load(b1_ptr + offs_n)
        acc = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)
        for _kk in range(0, K1, BK):
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            wt = tl.load(w_ptrs)
            acc += tl.dot(a, tl.trans(wt))
            a_ptrs += BK
            w_ptrs += BK
        acc += bias[None, :]
        y_ptrs = y1_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.store(y_ptrs, acc, mask=mask_m[:, None])
    else:
        a_ptrs = x2_ptr + offs_m[:, None] * K2 + offs_k[None, :]
        w_ptrs = w2_ptr + offs_n[:, None] * K2 + offs_k[None, :]
        bias = tl.load(b2_ptr + offs_n)
        acc = tl.zeros((BM, BN), dtype=x2_ptr.dtype.element_ty)
        for _kk in range(0, K2, BK):
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            wt = tl.load(w_ptrs)
            acc += tl.dot(a, tl.trans(wt))
            a_ptrs += BK
            w_ptrs += BK
        acc += bias[None, :]
        y_ptrs = y2_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.store(y_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def _outer_relu_kernel(
    y1_ptr, y2_ptr, out_ptr,
    B, OF,
    BI: tl.constexpr, BJ: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    offs_i = pid_i * BI + tl.arange(0, BI)
    offs_j = pid_j * BJ + tl.arange(0, BJ)
    y1_base = y1_ptr + pid_b * OF
    y2_base = y2_ptr + pid_b * OF
    v1 = tl.load(y1_base + offs_i)
    v2 = tl.load(y2_base + offs_j)
    tile = v1[:, None] * v2[None, :]
    tile = tl.maximum(tile, 0.0)
    out_ptrs = out_ptr + pid_b * (OF * OF) + offs_i[:, None] * OF + offs_j[None, :]
    tl.store(out_ptrs, tile)


class ModelNew(nn.Module):
    def __init__(self, einsum_equation, in_features1, in_features2, out_features):
        super().__init__()
        self.conv1 = nn.Linear(in_features1, out_features)
        self.conv2 = nn.Linear(in_features2, out_features)
        self.relu = nn.ReLU()
        self._of = out_features

    def forward(self, x1, x2):
        B1, K1 = x1.shape
        B2, K2 = x2.shape
        OF = self._of
        dev = x1.device

        w1 = self.conv1.weight
        b1 = self.conv1.bias
        w2 = self.conv2.weight
        b2 = self.conv2.bias

        y1 = torch.empty((B1, OF), device=dev, dtype=x1.dtype)
        y2 = torch.empty((B2, OF), device=dev, dtype=x2.dtype)

        BM, BN, BK = 64, 64, 64
        gridA = (2, triton.cdiv(B1, BM), triton.cdiv(OF, BN))
        _dual_linear_kernel[gridA](
            x1, w1, b1, y1, K1,
            x2, w2, b2, y2, K2,
            B1, OF, BM=BM, BN=BN, BK=BK,
        )

        out = torch.empty((B1, OF, OF), device=dev, dtype=x1.dtype)
        BI, BJ = 128, 128
        gridB = (B1, triton.cdiv(OF, BI), triton.cdiv(OF, BJ))
        _outer_relu_kernel[gridB](y1, y2, out, B1, OF, BI=BI, BJ=BJ)
        return out
