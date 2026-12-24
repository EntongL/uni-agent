import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    X_ptr, OUT_ptr,
    N, C, L, L_out,
    kernel_size, stride, padding,
    BLOCK_L: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_j = tl.program_id(2)

    # SELU constants
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772840177495500274

    # For each output position j, accumulate over kernel_size input positions
    # with SELU applied elementwise, then average.
    acc = tl.zeros((BLOCK_L,), dtype=X_ptr.dtype.element_ty)
    cnt = tl.zeros((BLOCK_L,), dtype=X_ptr.dtype.element_ty)

    for k in range(kernel_size):
        in_pos = pid_j * stride + k - padding
        # mask: valid if 0 <= in_pos < L
        valid = (in_pos >= 0) & (in_pos < L)
        # load input element for this (n, c, in_pos)
        x_val = tl.load(X_ptr + pid_n * C * L + pid_c * L + in_pos)
        # apply SELU
        selu_val = tl.where(x_val > 0, scale * x_val, scale * alpha * (tl.exp(x_val.to(tl.float32)) - 1.0)).to(X_ptr.dtype.element_ty)
        # accumulate
        acc += tl.where(valid, selu_val, 0.0)
        cnt += tl.where(valid, 1.0, 0.0)

    # average over valid elements
    result = acc / cnt

    # store
    out_idx = pid_n * C * L_out + pid_c * L_out + pid_j
    tl.store(OUT_ptr + out_idx, result)


@triton.jit
def _selu_avgpool1d_kernel_vec(
    X_ptr, OUT_ptr,
    N, C, L, L_out,
    kernel_size, stride, padding,
    KS: tl.constexpr,
):
    """Vectorized: each program handles one (n, c, j) output element."""
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_j = tl.program_id(2)

    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772840177495500274

    # offsets for kernel positions: 0..KS-1
    k_offsets = tl.arange(0, KS)
    in_positions = pid_j * stride + k_offsets - padding

    # bounds mask
    valid_mask = (in_positions >= 0) & (in_positions < L)

    # load all kernel elements at once
    base_ptr = X_ptr + pid_n * C * L + pid_c * L
    x_vals = tl.load(base_ptr + in_positions, mask=valid_mask, other=0.0)

    # apply SELU
    x_f32 = x_vals.to(tl.float32)
    selu_vals = tl.where(x_f32 > 0, scale * x_f32, scale * alpha * (tl.exp(x_f32) - 1.0))

    # sum and count
    valid_f = valid_mask.to(tl.float32)
    total = tl.sum(tl.where(valid_mask, selu_vals, 0.0))
    cnt = tl.sum(valid_f)

    result = (total / cnt).to(X_ptr.dtype.element_ty)

    out_idx = pid_n * C * L_out + pid_c * L_out + pid_j
    tl.store(OUT_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        ks = self.kernel_size
        stride = self.stride
        padding = self.padding
        L_out = (L + 2 * padding - ks) // stride + 1

        x_contig = x.contiguous()
        out = torch.empty((N, C, L_out), dtype=x_contig.dtype, device=x_contig.device)

        # next power of 2 for kernel_size
        KS_pow2 = triton.next_power_of_2(ks)

        grid = (N, C, L_out)
        _selu_avgpool1d_kernel_vec[grid](
            x_contig, out,
            N, C, L, L_out,
            ks, stride, padding,
            KS=KS_pow2,
        )
        return out
