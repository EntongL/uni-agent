import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    X_ptr, OUT_ptr,
    B, C, T_in, T_out,
    KERNEL_SIZE, STRIDE, PADDING,
    ALPHA, SCALE,
    BLOCK_TOUT: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)

    b = pid_bc // C
    c = pid_bc % C

    # base pointer for this (b, c) row in input
    x_base = X_ptr + b * C * T_in + c * T_in
    out_base = OUT_ptr + b * C * T_out + c * T_out

    tout_offsets = pid_t * BLOCK_TOUT + tl.arange(0, BLOCK_TOUT)
    tout_mask = tout_offsets < T_out

    # For each tout, the window in padded coords is [tout*STRIDE - PADDING, tout*STRIDE - PADDING + KERNEL_SIZE)
    # In original coords, valid range is [0, T_in)
    # We'll loop over kernel_size elements
    acc = tl.zeros((BLOCK_TOUT,), dtype=X_ptr.dtype.element_ty)
    cnt = tl.zeros((BLOCK_TOUT,), dtype=X_ptr.dtype.element_ty)

    for k in tl.range(0, KERNEL_SIZE):
        # input position for this k offset
        tin_pos = tout_offsets * STRIDE - PADDING + k
        # valid if 0 <= tin_pos < T_in and tout_mask
        valid = (tin_pos >= 0) & (tin_pos < T_in) & tout_mask
        # load input
        x_val = tl.load(x_base + tin_pos, mask=valid, other=0.0)
        # SELU: scale * max(x, alpha * (exp(x) - 1))
        exp_x = tl.exp(x_val)
        neg_branch = ALPHA * (exp_x - 1.0)
        selu_val = tl.where(x_val > 0, x_val, neg_branch)
        selu_val = SCALE * selu_val
        # accumulate
        acc += tl.where(valid, selu_val, 0.0)
        cnt += tl.where(valid, 1.0, 0.0)

    result = acc / cnt
    tl.store(out_base + tout_offsets, result, mask=tout_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # SELU constants (PyTorch values)
        self.alpha = 1.0507009873554804934193349852946
        self.scale = 1.0507009873554804934193349852946

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T_in = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        T_out = (T_in + 2 * P - K) // S + 1

        x_contig = x.contiguous()
        out = torch.empty((B, C, T_out), dtype=x_contig.dtype, device=x_contig.device)

        BLOCK_TOUT = 32
        grid = (B * C, triton.cdiv(T_out, BLOCK_TOUT))
        _selu_avgpool1d_kernel[grid](
            x_contig, out,
            B, C, T_in, T_out,
            K, S, P,
            self.alpha, self.scale,
            BLOCK_TOUT=BLOCK_TOUT,
        )
        return out
