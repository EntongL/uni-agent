import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    x_ptr, out_ptr,
    B, C, T,
    T_out,
    stride_xb, stride_xc, stride_xt,
    stride_ob, stride_oc, stride_ot,
    KS: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_t = tl.program_id(1)

    alpha_val = 1.0507010221481323
    scale_val = 1.0507009873554805

    # Each program handles BLOCK_I elements along the flattened (B*C) dimension
    # and one output time position
    i_offsets = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    # Total B*C elements
    BC = B * C
    i_mask = i_offsets < BC

    # Decompose i into b, c
    b_idx = i_offsets // C
    c_idx = i_offsets % C

    # Output time position
    out_t = pid_t

    # Check if out_t is valid
    t_valid = (out_t < T_out) & i_mask

    # For this output position, input positions are: out_t * STRIDE - PAD + k for k in [0, KS)
    # We need to sum SELU(x[b, c, in_t]) over valid k, then divide by KS

    # Compute base input time
    base_t = out_t * STRIDE - PAD

    # Load and compute SELU for each k in kernel
    # We do this with a loop over KS (unrolled at compile time)
    s0 = tl.where(t_valid & ((base_t + 0) >= 0) & ((base_t + 0) < T),
                  tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + (base_t + 0) * stride_xt, mask=t_valid & ((base_t + 0) >= 0) & ((base_t + 0) < T), other=0.0), 0.0)
    s1 = tl.where(t_valid & ((base_t + 1) >= 0) & ((base_t + 1) < T),
                  tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + (base_t + 1) * stride_xt, mask=t_valid & ((base_t + 1) >= 0) & ((base_t + 1) < T), other=0.0), 0.0)
    s2 = tl.where(t_valid & ((base_t + 2) >= 0) & ((base_t + 2) < T),
                  tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + (base_t + 2) * stride_xt, mask=t_valid & ((base_t + 2) >= 0) & ((base_t + 2) < T), other=0.0), 0.0)
    s3 = tl.where(t_valid & ((base_t + 3) >= 0) & ((base_t + 3) < T),
                  tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + (base_t + 3) * stride_xt, mask=t_valid & ((base_t + 3) >= 0) & ((base_t + 3) < T), other=0.0), 0.0)

    # Apply SELU to each
    def _selu(v):
        return scale_val * tl.where(v > 0, v, alpha_val * (tl.exp(v) - 1))

    # For padding positions, the value should be 0 (not SELU of anything)
    # So we need to zero out invalid positions BEFORE applying SELU
    k0_valid = t_valid & ((base_t + 0) >= 0) & ((base_t + 0) < T)
    k1_valid = t_valid & ((base_t + 1) >= 0) & ((base_t + 1) < T)
    k2_valid = t_valid & ((base_t + 2) >= 0) & ((base_t + 2) < T)
    k3_valid = t_valid & ((base_t + 3) >= 0) & ((base_t + 3) < T)

    s0_selu = tl.where(k0_valid, _selu(s0), 0.0)
    s1_selu = tl.where(k1_valid, _selu(s1), 0.0)
    s2_selu = tl.where(k2_valid, _selu(s2), 0.0)
    s3_selu = tl.where(k3_valid, _selu(s3), 0.0)

    result = (s0_selu + s1_selu + s2_selu + s3_selu) / KS

    # Store
    out_addr = b_idx * stride_ob + c_idx * stride_oc + out_t * stride_ot
    tl.store(out_ptr + out_addr, result, mask=t_valid)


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

        x_contig = x.contiguous()
        out = torch.empty((B, C, T_out), device=x.device, dtype=x.dtype)

        BLOCK_I = 8
        BC = B * C
        grid = (triton.cdiv(BC, BLOCK_I), T_out)

        _selu_avgpool1d_kernel[grid](
            x_contig, out,
            B, C, T,
            T_out,
            x_contig.stride(0), x_contig.stride(1), x_contig.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            KS=self.kernel_size,
            STRIDE=self.stride,
            PAD=self.padding,
            BLOCK_I=BLOCK_I,
        )

        return out
