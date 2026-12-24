import math

import torch
import triton
import triton.language as tl


@triton.jit
def _mean_mul_dim1_kernel(
    X, OUT, MULT,
    K,                       # size of reduced dim (dim=1)
    HW,                      # number of elements in the flattened tail after dim=1
    BLK_HW: tl.constexpr,    # tile size along the flattened HW axis
):
    # out[b, idx] = (sum_k x[b, k, idx]) / K * MULT
    # x contiguous (B, K, HW): element x[b,k,idx] at offset b*(K*HW) + k*HW + idx
    # out contiguous (B, HW): element out[b, idx] at offset b*HW + idx
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_hw = pid_hw * BLK_HW + tl.arange(0, BLK_HW)
    hw_mask = offs_hw < HW

    b64 = pid_b.to(tl.int64)
    row0 = b64 * (K * HW)                 # start of this b-block in x
    acc = tl.zeros((BLK_HW,), dtype=X.dtype.element_ty)
    for k in tl.range(0, K):
        ptrs = X + row0 + (k.to(tl.int64) * HW) + offs_hw
        acc += tl.load(ptrs, mask=hw_mask, other=0.0)

    inv_k = (1.0 / K).to(X.dtype.element_ty)
    acc = acc * inv_k * MULT

    optrs = OUT + b64 * HW + offs_hw
    tl.store(optrs, acc, mask=hw_mask)


def _flat_tail_count(shape_tail):
    # Product of the trailing spatial dims; empty tail yields 1. Computed host-side.
    return math.prod(shape_tail) if len(shape_tail) else 1


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        # Reference: mean over dim=1 (keepdim) then scalar multiply.
        # Contiguous memory => the reduced plane is a flat (K * HW) block per b.
        tail_shape = tuple(x.shape[2:])
        B = x.shape[0]
        K = x.shape[1]
        HW = _flat_tail_count(tail_shape)
        HWnz = HW if HW > 0 else 1

        out_flat = torch.empty((B, HW), device=x.device, dtype=x.dtype)

        BLK_HW = triton.next_power_of_2(HWnz)
        if BLK_HW > 1024:
            BLK_HW = 1024
        grid_hw = triton.cdiv(HWnz, BLK_HW)

        if B > 0 and HWnz > 0:
            _mean_mul_dim1_kernel[(B, grid_hw)](
                x, out_flat, float(self.multiplier),
                K, HW, BLK_HW,
            )

        return out_flat.reshape((B, 1) + tail_shape)
