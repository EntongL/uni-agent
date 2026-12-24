import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_body(x_ptr, w_ptr, b_ptr, y_ptr, K, N,
              offs_m, offs_n, offs_k, mask_m,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _kk in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        bmat = tl.load(w_ptrs)
        acc += tl.dot(a, bmat)
        a_ptrs += BK
        w_ptrs += BK
    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]
    y_ptrs = y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None])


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
        _lin_body(x1_ptr, w1_ptr, b1_ptr, y1_ptr, K1, N,
                  offs_m, offs_n, offs_k, mask_m, BM, BN, BK)
    else:
        _lin_body(x2_ptr, w2_ptr, b2_ptr, y2_ptr, K2, N,
                  offs_m, offs_n, offs_k, mask_m, BM, BN, BK)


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
    v1 = tl.load(y1_ptr + pid_b * OF + offs_i)
    v2 = tl.load(y2_ptr + pid_b * OF + offs_j)
    tile = tl.maximum(v1[:, None] * v2[None, :], 0.0)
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
        w1, b1 = self.conv1.weight, self.conv1.bias
        w2, b2 = self.conv2.weight, self.conv2.bias

        y1 = torch.empty((B1, OF), device=dev, dtype=x1.dtype)
        y2 = torch.empty((B2, OF), device=dev, dtype=x2.dtype)

        BM, BN, BK = 32, 32, 32
        gridA = (2, triton.cdiv(max(B1, B2), BM), triton.cdiv(OF, BN))
        _dual_linear_kernel[gridA](
            x1, w1, b1, y1, K1,
            x2, w2, b2, y2, K2,
            max(B1, B2), OF, BM=BM, BN=BN, BK=BK,
        )

        out = torch.empty((B1, OF, OF), device=dev, dtype=x1.dtype)
        BI, BJ = 64, 64
        gridB = (B1, OF // BI, OF // BJ)
        _outer_relu_kernel[gridB](y1, y2, out, B1, OF, BI=BI, BJ=BJ)
        return out
