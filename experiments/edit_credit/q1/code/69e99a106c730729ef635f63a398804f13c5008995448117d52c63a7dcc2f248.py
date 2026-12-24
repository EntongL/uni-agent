import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_avgpool1d_kernel(
    x_ptr, out_ptr,
    C, L_in, L_out,
    kernel_size, stride, padding,
    selu_scale, selu_alpha,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    base_in = x_ptr + pid_n * (C * L_in) + pid_c * L_in
    start = pid_o * stride - padding

    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)

    for k in tl.range(kernel_size):
        ii = start + k
        is_valid = (ii >= 0) & (ii < L_in)
        if is_valid:
            val = tl.load(base_in + ii)
            # SELU(x) = scale*x if x>=0 else scale*alpha*(exp(x)-1)
            pos = selu_scale * val
            neg = selu_scale * selu_alpha * (tl.exp(val) - 1.0)
            selu_val = tl.where(val >= 0, pos, neg)
            total += selu_val
        # out-of-bounds (padding) positions contribute 0 to the numerator

    # golden AvgPool1d divides the zero-padded window sum by the full kernel_size
    ks_f = tl.cast(kernel_size, x_ptr.dtype.element_ty)
    res = total / ks_f

    out_idx = pid_n * (C * L_out) + pid_c * L_out + pid_o
    tl.store(out_ptr + out_idx, res)


_SELU_SCALE = 1.0507009873554804934193349852946
_SELU_ALPHA = 1.6732632423543772840177575228683


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, L_in = x.shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding

        L_out = (L_in + 2 * padding - kernel_size) // stride + 1
        out = torch.empty((N, C, L_out), device=x.device, dtype=x.dtype)

        grid = (N, C, L_out)
        _selu_avgpool1d_kernel[grid](
            x, out,
            C, L_in, L_out,
            kernel_size, stride, padding,
            _SELU_SCALE, _SELU_ALPHA,
        )
        return out
