import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(
    inp_ptr, out_ptr,
    C_out, L_out,
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # Grid: (ceil(N * L_out / BLOCK_L), )
    # Each program handles BLOCK_L consecutive l_out positions for one n
    # Actually, let's do: Grid: (N, ceil(L_out / BLOCK_L))
    # Each program handles one n and BLOCK_L l_out positions, all C_out channels

    pid_n = tl.program_id(0)
    pid_l = tl.program_id(1)

    l_start = pid_l * BLOCK_L
    l_idx = l_start + tl.arange(0, BLOCK_L)
    c_idx = tl.arange(0, BLOCK_C)

    # Load tile: (BLOCK_C, BLOCK_L) from inp[n, c, l]
    # inp is (N, C_out, L_out), so inp[n, c, l] is at n*C_out*L_out + c*L_out + l
    l_mask = l_idx < L_out
    in_offsets = pid_n * C_out * L_out + c_idx[:, None] * L_out + l_idx[None, :]
    in_mask = l_mask[None, :]
    tile = tl.load(inp_ptr + in_offsets, mask=in_mask, other=float('-inf'))

    # Softmax over C_out (axis 0 of our tile)
    tile_max = tl.max(tile, axis=0)  # (BLOCK_L,)
    exp_tile = tl.exp(tile - tile_max[None, :])  # (BLOCK_C, BLOCK_L)
    exp_sum = tl.sum(exp_tile, axis=0)  # (BLOCK_L,)
    result = exp_tile / exp_sum[None, :]  # (BLOCK_C, BLOCK_L)

    # Store
    out_offsets = pid_n * C_out * L_out + c_idx[:, None] * L_out + l_idx[None, :]
    tl.store(out_ptr + out_offsets, result, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.softmax = nn.Softmax(dim=1)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride_val = self.stride
        padding_val = self.padding
        dilation_val = self.dilation

        eff_K = (K - 1) * dilation_val + 1
        L_out = (L + 2 * padding_val - eff_K) // stride_val + 1

        # Use PyTorch conv1d for exact numerical match
        conv_out = F.conv1d(x, self.conv1d.weight, self.conv1d.bias,
                           stride=stride_val, padding=padding_val, dilation=dilation_val)

        out = torch.empty((N, C_out, L_out), dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(C_out)
        BLOCK_L = 64

        grid = (N, triton.cdiv(L_out, BLOCK_L))
        _softmax_dim1_kernel[grid](
            conv_out, out,
            C_out, L_out,
            BLOCK_C=BLOCK_C,
            BLOCK_L=BLOCK_L,
        )
        return out
