import torch
import triton
import triton.language as tl


@triton.jit
def _mean_multiply_kernel(X_ptr, OUT_ptr, multiplier,
                          N, C, H, W,
                          BLOCK_C: tl.constexpr):
    # Each program handles one (n, h, w) element
    # pid maps to (n, h, w)
    pid = tl.program_id(0)
    # Total spatial elements per n: H * W
    HW = H * W
    n = pid // HW
    rem = pid % HW
    h = rem // W
    w = rem % W

    # Accumulate over C dimension
    acc = tl.zeros((), dtype=X_ptr.dtype.element_ty)
    for c_start in range(0, C, BLOCK_C):
        c_offsets = c_start + tl.arange(0, BLOCK_C)
        c_mask = c_offsets < C
        # Load x[n, c, h, w] for c in c_offsets
        # stride: x is (N, C, H, W) contiguous
        # offset = n*C*H*W + c*H*W + h*W + w
        offsets = (n * C + c_offsets) * HW + h * W + w
        mask = c_mask
        vals = tl.load(X_ptr + offsets, mask=mask)
        acc += tl.sum(vals)
    result = acc / C * multiplier
    # Output shape: (N, 1, H, W), offset = n*HW + h*W + w
    out_offset = n * HW + h * W + w
    tl.store(OUT_ptr + out_offset, result)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out_shape = (N, 1, H, W)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total_programs = N * HW
        BLOCK_C = triton.next_power_of_2(C)
        _mean_multiply_kernel[(total_programs,)](
            x, out, self.multiplier,
            N, C, H, W,
            BLOCK_C=BLOCK_C,
        )
        return out
