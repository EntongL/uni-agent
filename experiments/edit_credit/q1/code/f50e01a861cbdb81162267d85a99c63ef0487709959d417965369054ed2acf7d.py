import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, L_out,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """
    Direct conv1d + (x >= 0) boolean kernel.
    Grid: (C_out * cdiv(L_out, BLOCK_T), cdiv(B, BLOCK_B))
    Each program handles BLOCK_T output positions for one (oc, tile) and BLOCK_B batches.
    out[b, oc, t] = (bias[oc] + sum_ic sum_k x[b, ic, t+k] * w[oc, ic, k]) >= 0
    """
    pid0 = tl.program_id(0)  # oc * num_tiles + tile
    pid1 = tl.program_id(1)  # batch group

    num_tiles = tl.cdiv(L_out, BLOCK_T)
    pid_oc = pid0 // num_tiles
    pid_t = pid0 % num_tiles

    # output tile positions
    t_start = pid_t * BLOCK_T
    t_offsets = t_start + tl.arange(0, BLOCK_T)
    t_mask = t_offsets < L_out

    # batch range for this program
    b_start = pid1 * BLOCK_B

    # load bias
    bias_val = tl.load(b_ptr + pid_oc)

    # For each batch in this group, compute the conv1d + ge(0)
    for bi in tl.static_range(BLOCK_B):
        b_idx = b_start + bi

        acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)

        # loop over in_channels
        for ic in range(C_in):
            for k in tl.static_range(K):
                # load weight scalar: w[oc, ic, k]
                w_val = tl.load(w_ptr + pid_oc * (C_in * K) + ic * K + k)
                # load x slice: x[b, ic, t_start + t_offsets + k]
                x_offsets = b_idx * (C_in * L) + ic * L + (t_start + t_offsets + k)
                x_vals = tl.load(x_ptr + x_offsets, mask=t_mask, other=0.0)
                acc += x_vals * w_val

        acc += bias_val

        # ge: acc >= 0 produces int (1 or 0)
        ge_val = (acc >= 0.0).to(tl.int32)

        # store as bool (int8 in memory)
        out_offsets = b_idx * (C_out * L_out) + pid_oc * L_out + t_offsets
        tl.store(out_ptr + out_offsets, ge_val.to(tl.int8), mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1  # padding=0

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_T = 64
        BLOCK_B = 8
        num_tiles = triton.cdiv(L_out, BLOCK_T)
        grid0 = C_out * num_tiles
        grid1 = triton.cdiv(B, BLOCK_B)

        _conv1d_ge_kernel[(grid0, grid1)](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L, L_out,
            K=K,
            BLOCK_T=BLOCK_T,
            BLOCK_B=BLOCK_B,
        )

        return out
