import torch
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_transpose_kernel(
    X_ptr, OUT_ptr,
    B, C, L, O,
    kernel_size, stride_val, padding_val,
    BLOCK_L: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_l = tl.program_id(2)

    l_start = pid_l * BLOCK_L
    l_offsets = tl.arange(0, BLOCK_L)
    l_mask = (l_start + l_offsets) < L

    # window in the C dimension for output position pid_o
    win_start = pid_o * stride_val - padding_val
    # k_idx in [0, kernel_size) maps to c = win_start + k_idx
    k_offsets = tl.arange(0, BLOCK_K)
    c_vals = win_start + k_offsets  # actual channel index for each k position

    # valid: k_idx < kernel_size AND 0 <= c_vals < C
    k_valid = (k_offsets < kernel_size) & (c_vals >= 0) & (c_vals < C)

    # We accumulate over k dimension for each l
    # Load shape: [BLOCK_K, BLOCK_L] then sum over K where valid
    # X layout: X[b, c, l] -> offset = b*C*L + c*L + l
    base_x = X_ptr + pid_b * C * L + l_start + l_offsets  # [BLOCK_L]
    # For each k, c = c_vals[k], load X[b, c_vals[k], l_start+l_offsets]
    # We do this in a loop over BLOCK_K (small, unrolled by Triton)
    total = tl.zeros([BLOCK_L], dtype=X_ptr.dtype.element_ty)
    cnt = tl.zeros([BLOCK_L], dtype=X_ptr.dtype.element_ty)

    for k in tl.static_range(BLOCK_K):
        c_k = win_start + k
        valid_k = (k < kernel_size) & (c_k >= 0) & (c_k < C)
        if valid_k:
            x_vals = tl.load(base_x + c_k * L, mask=l_mask, other=0.0)
            total += x_vals
            cnt += 1.0

    out_vals = total / cnt
    # OUT layout: OUT[b, o, l] -> offset = b*O*L + o*L + l
    out_ptr = OUT_ptr + pid_b * O * L + pid_o * L + l_start + l_offsets
    tl.store(out_ptr, out_vals, mask=l_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C, L = x.shape
        kernel_size = self.kernel_size
        stride_val = self.stride
        padding_val = self.padding
        # Output length after AvgPool1d on dim of size C:
        # padded_C = C + 2*padding
        # O = (padded_C - kernel_size) // stride + 1
        padded_C = C + 2 * padding_val
        O = (padded_C - kernel_size) // stride_val + 1

        OUT = torch.empty((B, O, L), device=x.device, dtype=x.dtype)

        BLOCK_L = triton.next_power_of_2(L)
        if BLOCK_L < 16:
            BLOCK_L = 16
        # BLOCK_K must be >= kernel_size and power of 2
        BLOCK_K = triton.next_power_of_2(kernel_size)
        if BLOCK_K < 2:
            BLOCK_K = 2

        grid = (B, O, triton.cdiv(L, BLOCK_L))
        _avgpool1d_transpose_kernel[grid](
            x, OUT,
            B, C, L, O,
            kernel_size, stride_val, padding_val,
            BLOCK_L=BLOCK_L,
            BLOCK_K=BLOCK_K,
        )
        return OUT
