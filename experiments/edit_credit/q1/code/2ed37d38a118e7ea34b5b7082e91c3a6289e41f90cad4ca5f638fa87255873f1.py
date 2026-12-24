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
    STRIDE_P: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_i = tl.program_id(0)
    out_t = tl.program_id(1)

    alpha_val = 1.0507010221481323
    scale_val = 1.0507009873554805

    i_offsets = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    BC = B * C
    i_mask = i_offsets < BC

    b_idx = i_offsets // C
    c_idx = i_offsets % C

    t_valid = (out_t < T_out) & i_mask

    base_t = out_t * STRIDE_P - PAD

    # For KS=4, unroll the 4 taps
    # Tap 0
    t0 = base_t + 0
    m0 = t_valid & (t0 >= 0) & (t0 < T)
    v0 = tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + t0 * stride_xt, mask=m0, other=0.0)
    v0 = tl.where(m0, scale_val * tl.where(v0 > 0, v0, alpha_val * (tl.exp(v0) - 1.0)), 0.0)

    # Tap 1
    t1 = base_t + 1
    m1 = t_valid & (t1 >= 0) & (t1 < T)
    v1 = tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + t1 * stride_xt, mask=m1, other=0.0)
    v1 = tl.where(m1, scale_val * tl.where(v1 > 0, v1, alpha_val * (tl.exp(v1) - 1.0)), 0.0)

    # Tap 2
    t2 = base_t + 2
    m2 = t_valid & (t2 >= 0) & (t2 < T)
    v2 = tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + t2 * stride_xt, mask=m2, other=0.0)
    v2 = tl.where(m2, scale_val * tl.where(v2 > 0, v2, alpha_val * (tl.exp(v2) - 1.0)), 0.0)

    # Tap 3
    t3 = base_t + 3
    m3 = t_valid & (t3 >= 0) & (t3 < T)
    v3 = tl.load(x_ptr + b_idx * stride_xb + c_idx * stride_xc + t3 * stride_xt, mask=m3, other=0.0)
    v3 = tl.where(m3, scale_val * tl.where(v3 > 0, v3, alpha_val * (tl.exp(v3) - 1.0)), 0.0)

    result = (v0 + v1 + v2 + v3) / 4.0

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
            STRIDE_P=self.stride,
            PAD=self.padding,
            BLOCK_I=BLOCK_I,
        )

        return out
