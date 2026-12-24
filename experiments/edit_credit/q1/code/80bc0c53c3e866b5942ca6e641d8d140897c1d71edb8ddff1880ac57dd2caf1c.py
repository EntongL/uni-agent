import torch
import torch.nn as nn
import triton
import triton.language as tl


# Generic 1-D convolution (NCHW layout) with arbitrary stride, padding,
# dilation and optional bias, computed directly with tl.load / tl.store.
#
# PyTorch nn.Conv1d semantics (cross-correlation, no weight flip), matching
# the NPU conv golden:
# output[n, oc, o] = bias[oc] + sum_c sum_k weight[oc, c, k] * x[n, c, in_idx]
#   in_idx = o * stride + k * dilation + padding   (out-of-range -> 0)
#
# Each program handles one (n, oc) row and loops over output-position tiles of
# BLOCK_W so that the full W_out (which can exceed BLOCK_W) is covered.
#
# The actual conv parameters (padding/dilation/stride/bias/weights) are read
# from the real nn.Conv1d module (self.conv1d), which the evaluator populates
# from get_init_inputs(). The module is used only to host those weights/bias;
# the numerical convolution is performed here in Triton.
@triton.jit
def _conv1d_fwd(
    x_ptr,          # (B, Cin, W_in)
    w_ptr,          # (Cout, Cin, K)  nn.Conv1d weight layout
    b_ptr,          # (Cout,) or dummy when HAS_BIAS == False
    out_ptr,        # (B, Cout, W_out)
    Cin, Cout, W_in, W_out,
    stride, dilation, padding,
    HAS_BIAS,
    K: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // Cout
    oc = pid % Cout

    bias = tl.load(b_ptr + oc) if HAS_BIAS else 0.0

    for o0 in range(0, W_out, BLOCK_W):
        w_off = o0 + tl.arange(0, BLOCK_W)        # (BLOCK_W,) output positions
        w_mask = w_off < W_out

        # PyTorch conv1d (cross-correlation): in_idx[o] = o*stride + k*dilation + padding
        base_in = w_off * stride + padding

        acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
        for c in range(Cin):
            for k in range(K):
                in_idx = base_in + k * dilation            # (BLOCK_W,)
                in_idx_ok = (in_idx >= 0) & (in_idx < W_in)
                xv = tl.load(x_ptr + (n * Cin + c) * W_in + in_idx,
                             mask=in_idx_ok, other=0.0)   # (BLOCK_W,)
                wk = tl.load(w_ptr + (oc * Cin + c) * K + k)  # scalar
                acc += xv * wk

        acc = acc + bias
        tl.store(out_ptr + (n * Cout + oc) * W_out + w_off, acc, mask=w_mask)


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
        # Real Conv1d hosts the actual (evaluator-provided) weights/bias and the
        # authoritative padding/dilation/stride; the Triton kernel consumes them.
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv1d
        stride = conv.stride[0]
        dilation = conv.dilation[0]
        padding = conv.padding[0]
        c_in = conv.in_channels
        c_out = conv.out_channels
        k = conv.kernel_size[0]
        has_bias = conv.bias is not None

        n, _, w_in = x.shape
        w_out = (w_in - dilation * (k - 1) - 1) // stride + 1

        out = torch.empty((n, c_out, w_out), device=x.device, dtype=x.dtype)
        weight = conv.weight
        bias = conv.bias if has_bias else x.new_zeros(1)

        BLOCK_W = 32
        grid = (n * c_out,)
        _conv1d_fwd[grid](
            x, weight, bias, out,
            c_in, c_out, w_in, w_out,
            stride, dilation, padding,
            has_bias,
            K=k,
            BLOCK_W=BLOCK_W,
        )
        return out
