import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_avgpool1d_kernel(
    X_ptr, OUT_ptr,
    B, C, L,
    stride_val, padding_val,
    OUT_C,
    KS: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """
    X shape: (B, C, L) contiguous
    out[b, oc, l] = (1/KS) * sum_{i=0}^{KS-1} X[b, c_base+i, l] (0 if c out of range)
    where c_base = oc * stride_val - padding_val
    """
    pid_bc = tl.program_id(0)
    pid_l = tl.program_id(1)

    b = pid_bc // OUT_C
    oc = pid_bc % OUT_C

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L

    c_base = oc * stride_val - padding_val

    total = tl.zeros((BLOCK_L,), dtype=X_ptr.dtype.element_ty)
    for i in tl.static_range(KS):
        c_idx = c_base + i
        # c_idx is a scalar; check bounds
        c_ok = (c_idx >= 0) & (c_idx < C)
        # clamp for safe pointer arithmetic
        c_clamped = tl.where(c_ok, c_idx, 0)
        full_mask = l_mask & c_ok
        vals = tl.load(X_ptr + (b * C + c_clamped) * L + l_offs, mask=full_mask, other=0.0)
        total += vals

    avg = total * (1.0 / KS)

    out_ptrs = OUT_ptr + (b * OUT_C + oc) * L + l_offs
    tl.store(out_ptrs, avg, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.out_c = (in_channels + 2 * padding - kernel_size) // stride + 1

    def forward(self, x):
        B, C, L = x.shape
        OUT_C = self.out_c
        out = torch.empty((B, OUT_C, L), device=x.device, dtype=x.dtype)

        BLOCK_L = triton.next_power_of_2(L)
        grid = (B * OUT_C, triton.cdiv(L, BLOCK_L))
        _transpose_avgpool1d_kernel[grid](
            x, out,
            B, C, L,
            self.stride, self.padding,
            OUT_C,
            KS=self.kernel_size,
            BLOCK_L=BLOCK_L,
        )
        return out
