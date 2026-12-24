import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    alpha_val = 1.0507010221481323
    scale_val = 1.0507009873554805

    x = tl.load(x_ptr + offsets, mask=mask)
    # SELU: scale * x if x > 0, scale * alpha * (exp(x) - 1) if x <= 0
    pos = x > 0
    exp_part = alpha_val * (tl.exp(x) - 1.0)
    selu_x = scale_val * tl.where(pos, x, exp_part)
    tl.store(y_ptr + offsets, selu_x, mask=mask)


@triton.jit
def _avgpool1d_kernel(y_ptr, out_ptr,
    B, C, T, T_out,
    sx_b, sx_c, sx_t,
    so_b, so_c, so_t,
    KS: tl.constexpr,
    STRIDE_P: tl.constexpr,
    PAD: tl.constexpr,
    BC: tl.constexpr,
):
    # Grid: (B*C, T_out) - each program computes one output element
    bc_idx = tl.program_id(0)
    out_t = tl.program_id(1)

    b_idx = bc_idx // C
    c_idx = bc_idx % C

    base_t = out_t * STRIDE_P - PAD

    # Sum over KS taps
    total = 0.0
    for k in tl.static_range(KS):
        in_t = base_t + k
        valid = (in_t >= 0) & (in_t < T)
        # Load y[b, c, in_t] if valid, else 0
        addr = b_idx * sx_b + c_idx * sx_c + in_t * sx_t
        val = tl.load(y_ptr + addr, mask=valid, other=0.0)
        total += val

    result = total / KS

    out_addr = b_idx * so_b + c_idx * so_c + out_t * so_t
    tl.store(out_ptr + out_addr, result)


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
        n_elements = B * C * T

        x_contig = x.contiguous()
        y = torch.empty_like(x_contig)
        out = torch.empty((B, C, T_out), device=x.device, dtype=x.dtype)

        # Kernel 1: SELU elementwise
        BLOCK_SIZE = 1024
        grid_selu = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _selu_kernel[grid_selu](x_contig, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        # Kernel 2: AvgPool1d
        # y is [B, C, T] contiguous, so strides are (C*T, T, 1)
        y_contig = y.contiguous()
        BC_total = B * C
        grid_pool = (BC_total, T_out)
        _avgpool1d_kernel[grid_pool](
            y_contig, out,
            B, C, T, T_out,
            y_contig.stride(0), y_contig.stride(1), y_contig.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            KS=self.kernel_size,
            STRIDE_P=self.stride,
            PAD=self.padding,
            BC=BC_total,
        )

        return out
