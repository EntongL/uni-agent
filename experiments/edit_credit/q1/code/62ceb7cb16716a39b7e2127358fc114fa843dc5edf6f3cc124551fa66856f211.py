import torch
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_transpose_kernel(
    X, OUT,
    B, C, L,
    C_out,
    kernel_size, stride, padding,
    BLOCK_L: tl.constexpr,
):
    pid_bo = tl.program_id(0)  # b * C_out + o
    pid_l = tl.program_id(1)   # L tile index

    b = pid_bo // C_out
    o = pid_bo % C_out

    # Start position in C dimension for this output position
    start = o * stride - padding

    l_offsets = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offsets < L

    # Accumulate sum over the kernel window in C dimension
    # count_include_pad=True (default for AvgPool1d): divide by kernel_size always
    _acc = tl.zeros((BLOCK_L,), dtype=X.dtype.element_ty)

    for k in tl.range(0, kernel_size):
        c = start + k
        c_valid = (c >= 0) & (c < C)
        if c_valid:
            x_ptrs = X + (b * C + c) * L + l_offsets
            x_vals = tl.load(x_ptrs, mask=l_mask, other=0.0)
            _acc += x_vals
        # if not c_valid, padded value is 0, adds nothing to sum

    # Average with count_include_pad=True: divide by kernel_size
    out_vals = _acc / kernel_size.to(X.dtype.element_ty)

    # Store to out[b, o, l_offsets]
    out_ptrs = OUT + (b * C_out + o) * L + l_offsets
    tl.store(out_ptrs, out_vals, mask=l_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.C_out = (in_channels + 2 * padding - kernel_size) // stride + 1

    def forward(self, x):
        B, C, L = x.shape
        C_out = self.C_out
        OUT = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)

        BLOCK_L = triton.next_power_of_2(L)
        grid = (B * C_out, triton.cdiv(L, BLOCK_L))

        _avgpool1d_transpose_kernel[grid](
            x, OUT,
            B, C, L,
            C_out,
            self.kernel_size, self.stride, self.padding,
            BLOCK_L=BLOCK_L,
        )
        return OUT
