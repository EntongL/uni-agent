import torch
import triton
import triton.language as tl


@triton.jit
def _mean_mul_dim1_kernel(
    X, OUT, MULT,
    K,              # size of reduced dim (dim=1)
    HW,             # number of elements in the flattened tail after dim=1
    BLK_HW,         # tile size along the flattened HW axis
):
    # out[b, idx] = (sum_k x[b, k, idx]) / K * MULT
    # x is contiguous (B, K, HW); element x[b,k,idx] at offset b*(K*HW) + k*HW + idx
    # out is contiguous (B, HW); element out[b, idx] at offset b*HW + idx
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


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        # Reference: reduce dim=1 with keepdim, then scalar multiply.
        # General form over ndim>=2: leading = x.shape[:1], red = x.shape[1],
        # tail = x.shape[2:]. Contiguous memory => x[b,k,tail...] strides let us
        # treat the reduced plane as a flat (K * HW) block per b.
        shape = list(x.shape)
        dev = x.device
        dtype = x.dtype
        B = shape[0]
        K = shape[1]
        tail_shape = shape[2:] if len(shape) > 2 else []
        HW = 1
        for d in tail_shape:
            HW *= d

        # out logical shape == reference: (B, 1, *tail_shape)
        out_contig_shape = [B, HW]
        out_flat = torch.empty(out_contig_shape, device=dev, dtype=dtype)

        # choose tile covering HW (small here); keep <= next_pow2(HW) but sane cap
        HWnz = max(1, HW)
        BLK_HW = max(1, min(triton.next_power_of_2(HWnz), 1024))
        grid_hw = max(1, triton.cdiv(HWnz, BLK_HW))
        # For HW==0 there is nothing to write; skip launch.
        if HWnz > 0 and B > 0:
            _mean_mul_dim1_kernel[(B, grid_hw)](
                x, out_flat, float(self.multiplier),
                K, HW, BLK_HW,
            )

        out_shape = [B, 1] + tail_shape
        return out_flat.reshape(out_shape)
