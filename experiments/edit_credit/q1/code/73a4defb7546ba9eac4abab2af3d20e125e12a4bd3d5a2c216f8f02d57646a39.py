import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_selu_avgpool(x_ptr, out_ptr,
    B, C, T, T_out,
    KS: tl.constexpr,
    STRIDE_P: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Grid: (C, cdiv(T_out, BLOCK_T))
    # Each program handles one channel, BLOCK_T output time positions, all B batches
    # Actually let's do: Grid: (B, C, cdiv(T_out, BLOCK_T))
    # But max 3D grid... let's use 2D: (B*C, cdiv(T_out, BLOCK_T))

    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)

    b_idx = pid_bc // C
    c_idx = pid_bc % C

    alpha_val = 1.0507010221481323
    scale_val = 1.0507009873554805

    # Input base pointer for this (b,c) slice: x[b, c, :]
    # x is [B, C, T] contiguous, so x[b,c,t] is at offset b*C*T + c*T + t
    x_base = x_ptr + b_idx * C * T + c_idx * T
    # Output base: out[b, c, :]
    # out is [B, C, T_out] contiguous, so out[b,c,t] is at offset b*C*T_out + c*T_out + t
    out_base = out_ptr + b_idx * C * T_out + c_idx * T_out

    t_start = pid_t * BLOCK_T
    t_range = t_start + tl.arange(0, BLOCK_T)
    t_mask = t_range < T_out

    # For each output t, we need inputs at: t*STRIDE_P - PAD + k for k in [0,KS)
    # We'll process BLOCK_T output positions at once
    # For each k, load a vector of BLOCK_T values

    acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)

    for k in tl.static_range(KS):
        # Input time positions for this k
        in_t = t_range * STRIDE_P - PAD + k
        in_mask = t_mask & (in_t >= 0) & (in_t < T)
        in_t_safe = tl.where(in_mask, in_t, 0)

        # Load SELU inputs
        vals = tl.load(x_base + in_t_safe, mask=in_mask, other=0.0)

        # Apply SELU only where valid
        selu_pos = vals > 0
        selu_neg = alpha_val * (tl.exp(vals) - 1.0)
        selu_vals = scale_val * tl.where(selu_pos, vals, selu_neg)
        # Zero out invalid positions
        selu_vals = tl.where(in_mask, selu_vals, 0.0)

        acc += selu_vals

    result = acc / KS

    tl.store(out_base + t_range, result, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        T_out = (T + 2 * self.padding - self.kernel_size) // self.stride + 1

        x_flat = x.contiguous().view(-1)
        out = torch.empty((B, C, T_out), device=x.device, dtype=x.dtype)
        out_flat = out.contiguous().view(-1)

        BLOCK_T = 32
        grid = (B * C, triton.cdiv(T_out, BLOCK_T))

        _fused_selu_avgpool[grid](
            x_flat, out_flat,
            B, C, T, T_out,
            KS=self.kernel_size,
            STRIDE_P=self.stride,
            PAD=self.padding,
            BLOCK_OC=1,
            BLOCK_T=BLOCK_T,
        )

        return out
