import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_batch_kernel(
    x_ptr, sum_ptr, sumsq_ptr,
    HW,
    BLOCK_HW: tl.constexpr,
):
    # 3D grid: (n, c, 0). Each (n, c) program reduces its channel plane to
    # (sum, sum-of-squares) and accumulates into the batch-wide accumulators.
    # The n==0 programs initialize the accumulators to zero before adding.
    n = tl.program_id(0)
    c = tl.program_id(1)
    if n == 0:
        tl.store(sum_ptr + c, 0.0)
        tl.store(sumsq_ptr + c, 0.0)
    base = x_ptr + (n * HW + c)
    s = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    sq = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for h0 in range(0, HW, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        h_mask = h_off < HW
        x = tl.load(base + h_off, mask=h_mask, other=0.0)
        s += tl.sum(x)
        sq += tl.sum(x * x)
    tl.atomic_add(sum_ptr + c, tl.sum(s))
    tl.atomic_add(sumsq_ptr + c, tl.sum(sq))


@triton.jit
def _bn_normalize_kernel(
    x_ptr, out_ptr, sum_ptr, sumsq_ptr, weight_ptr, bias_ptr,
    Ctot, HW, B, eps,
    BLOCK_HW: tl.constexpr,
):
    # 3D grid: (n, c, 0). Normalizes channel c of x using the batch-wide
    # mean/var and writes it into the concatenated output at channel c
    # (out has Ctot channels; the caller passes the correct out offset).
    n = tl.program_id(0)
    c = tl.program_id(1)
    sum_all = tl.load(sum_ptr + c)
    sumsq_all = tl.load(sumsq_ptr + c)
    mean = sum_all / (B * HW)
    var = sumsq_all / (B * HW) - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    base = x_ptr + (n * HW + c)
    obase = out_ptr + (n * Ctot + c) * HW
    for h0 in range(0, HW, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        h_mask = h_off < HW
        x = tl.load(base + h_off, mask=h_mask, other=0.0)
        y = (x - mean) * rstd * weight + bias
        tl.store(obase + h_off, y, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        Ctot = C1 + C2
        HW = H * W

        out = torch.empty((B, Ctot, H, W), dtype=x1.dtype, device=x1.device)
        sums = torch.empty(Ctot, dtype=x1.dtype, device=x1.device)
        sumsq = torch.empty(Ctot, dtype=x1.dtype, device=x1.device)

        BLOCK_HW = 256

        _bn_batch_kernel[(B, C1, 1)](x1, sums, sumsq, HW, BLOCK_HW=BLOCK_HW)
        _bn_batch_kernel[(B, C2, 1)](x2, sums[C1:], sumsq[C1:], HW, BLOCK_HW=BLOCK_HW)

        _bn_normalize_kernel[(B, C1, 1)](
            x1, out, sums, sumsq, self.bn1.weight, self.bn1.bias,
            Ctot, HW, B, self.bn1.eps, BLOCK_HW=BLOCK_HW,
        )
        _bn_normalize_kernel[(B, C2, 1)](
            x2, out[:, C1:], sums[C1:], sumsq[C1:], self.bn2.weight, self.bn2.bias,
            Ctot, HW, B, self.bn2.eps, BLOCK_HW=BLOCK_HW,
        )

        return out
