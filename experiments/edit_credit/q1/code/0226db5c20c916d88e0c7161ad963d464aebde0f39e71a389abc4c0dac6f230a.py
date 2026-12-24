import torch
import triton
import triton.language as tl


@triton.jit
def _avgpool_transpose_kernel(
    X, OUT,
    B, C_in, L, C_out,
    stride_val, padding_val,
    BLOCK_L: tl.constexpr,
    KS_CONST: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // C_out
    o = pid % C_out

    l_offsets = tl.arange(0, BLOCK_L)
    l_mask = l_offsets < L

    c_base = o * stride_val - padding_val

    acc = tl.zeros((BLOCK_L,), dtype=X.dtype.element_ty)
    for k in tl.static_range(KS_CONST):
        c_idx = c_base + k
        in_bounds = (c_idx >= 0) & (c_idx < C_in)
        if in_bounds:
            ptrs = X + (b * C_in + c_idx) * L + l_offsets
            vals = tl.load(ptrs, mask=l_mask, other=0.0)
            acc += vals

    acc = acc / KS_CONST

    out_ptrs = OUT + (b * C_out + o) * L + l_offsets
    tl.store(out_ptrs, acc, mask=l_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C_in, L = x.shape
        KS = self.kernel_size
        stride_val = self.stride
        padding_val = self.padding

        C_out = (C_in + 2 * padding_val - KS) // stride_val + 1

        out = torch.empty((B, C_out, L), dtype=x.dtype, device=x.device)

        BLOCK_L = triton.next_power_of_2(L)
        grid = (B * C_out,)

        _avgpool_transpose_kernel[grid](
            x, out,
            B, C_in, L, C_out,
            stride_val, padding_val,
            BLOCK_L=BLOCK_L,
            KS_CONST=KS,
        )
        return out
