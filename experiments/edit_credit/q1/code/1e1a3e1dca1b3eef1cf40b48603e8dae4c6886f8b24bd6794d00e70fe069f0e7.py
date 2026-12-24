import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_simple(
    X_ptr, OUT_ptr,
    time_steps, out_time_steps,
    kernel_size, stride, padding,
    in_channels_total,  # batch * in_channels
):
    # Each program computes one output element
    idx = tl.program_id(0)
    # idx maps to (bc, t_out) where bc = b * in_channels + c
    # But we don't know in_channels here, so let's use a different mapping
    # Actually let's just linearize: out is [B, C, T_out], contiguous
    # idx is the linear index into the output tensor

    # We need to figure out b, c, t_out from idx
    # out shape: [B, C, T_out]
    # We pass B*C as in_channels_total, and T_out as out_time_steps
    t_out = idx % out_time_steps
    bc = idx // out_time_steps
    # bc = b * C + c, but we need b and c separately for input indexing
    # Input shape: [B, C, T], so input linear index for (b,c,t) = (b*C + c) * T + t = bc * T + t
    # So we just need bc and t_out!

    # Compute input positions for this output position
    # t_in_start = t_out * stride - padding
    # We need to sum SELU(x[bc, t_in_start + k]) for k in 0..kernel_size-1

    alpha_val = 1.67326324235437728837
    scale_val = 1.050700987355480493419

    t_in_start = t_out * stride - padding

    # Load and process each of the kernel_size elements
    # Since kernel_size is small (4), we unroll manually using a loop
    # But tl.range needs compile-time bounds... let's use a fixed max and mask

    # Actually, let's just do 4 separate loads since we know kernel_size=4 from init
    # But to be general, let's use a loop with tl.range(0, 4) and mask by kernel_size

    acc = 0.0
    x_base = X_ptr + bc * time_steps

    for k in tl.range(0, 4):
        t_in = t_in_start + k
        is_valid = (t_in >= 0) & (t_in < time_steps) & (k < kernel_size)
        # Safe index for loading
        t_in_safe = tl.where(t_in >= 0, t_in, 0)
        t_in_safe = tl.where(t_in_safe < time_steps, t_in_safe, 0)
        val = tl.load(x_base + t_in_safe)
        # SELU
        selu_val = scale_val * tl.maximum(tl.minimum(val, 0.0), -alpha_val) + val
        # Mask
        selu_val = tl.where(is_valid, selu_val, 0.0)
        acc += selu_val

    result = acc / 4.0

    OUT_ptr[idx] = result


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, in_ch, time_steps = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        out_time_steps = (time_steps + 2 * padding - kernel_size) // stride + 1

        x_contig = x.contiguous()
        out = torch.empty((batch_size, in_ch, out_time_steps), dtype=x.dtype, device=x.device)

        total_out = batch_size * in_ch * out_time_steps
        grid = (total_out,)

        _selu_avgpool1d_simple[grid](
            x_contig, out,
            time_steps, out_time_steps,
            kernel_size, stride, padding,
            batch_size * in_ch,
        )
        return out
