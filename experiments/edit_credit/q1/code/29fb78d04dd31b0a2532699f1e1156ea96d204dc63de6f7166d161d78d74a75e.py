import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_flat_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, W, W_out,
    stride, padding, dilation,
    C_in_c: tl.constexpr,
    K_c: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Each program handles one (b, oc) pair, all W_out positions at once."""
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    t_idx = tl.arange(0, BLOCK_W)
    t_mask = t_idx < W_out

    # Load bias
    bias_val = tl.load(b_ptr + pid_oc)

    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)

    for ic in tl.static_range(C_in_c):
        for k in tl.static_range(K_c):
            pos = t_idx * stride - padding + k * dilation
            pos_mask = (pos >= 0) & (pos < W) & t_mask
            x_val = tl.load(x_ptr + pid_b * C_in_c * W + ic * W + pos, mask=pos_mask, other=0.0)
            w_val = tl.load(w_ptr + pid_oc * C_in_c * K_c + ic * K_c + k)
            acc += x_val * w_val

    acc += bias_val

    out_ptrs = out_ptr + pid_b * C_out * W_out + pid_oc * W_out + t_idx
    tl.store(out_ptrs, acc, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, W = x.shape
        C_out = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        stride = self.conv1d.stride[0]
        padding = self.conv1d.padding[0]
        dilation = self.conv1d.dilation[0]

        W_out = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1

        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        weight = self.conv1d.weight
        bias = self.conv1d.bias

        # Next power of 2 >= W_out for block size
        BLOCK_W = triton.next_power_of_2(W_out)

        grid = (B, C_out)
        _conv1d_flat_kernel[grid](
            x, weight, bias, out,
            B, C_in, C_out, W, W_out,
            stride, padding, dilation,
            C_in_c=C_in,
            K_c=K,
            BLOCK_W=BLOCK_W,
        )
        return out
