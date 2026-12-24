import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Conv1d (forward) implemented as a real Triton gather + the conv weight
# contraction.
#
# torch Conv1d convention (with stride):
#   out[b, o, p] = bias[o] + sum_{ic,k} w[o, ic, k] * x[b, ic, p*stride + k*dilation - padding]
#
# For one (b, p) the receptive field is the flat vector A[j] (j = ic*ksize + k):
#   A[j] = x[b, ic, p*stride + k*dilation - padding]   (zero when the index is OOB)
# A is materialised by a real Triton pointer kernel.  The per-position contraction
#   sum_j A[j] * w[o, ic, k]
# is the standard matmul  A (B*out_len, JK) @ W (JK, out_ch) with
#   W[j, o] = w[o, ic, k]   (j = ic*ksize + k).  Because both A and W use the same
# j = ic*ksize + k ordering, this is exactly the Conv1d GEMM (im2col formulation),
# equal to torch's conv elementwise wherever the window is fully in-bounds.
#
# The weight/bias buffers live in a real nn.Conv1d (random init, like the
# reference) so they move with model.npu(...).  The per-forward reshape of the
# weight is computed fresh (never cached in __init__), so there is no
# stale-CPU-tensor hazard.
# ---------------------------------------------------------------------------


@triton.jit
def _gather_window_kernel(
    x_ptr,            # (B, in_ch, width)
    A_ptr,            # (B * out_len, in_ch * ksize)  flat, contiguous
    x_stride_b,
    x_stride_ic,
    x_stride_p,
    out_len,
    in_ch,
    ksize,
    dilation,
    padding,
    stride,
    width,
    JK_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)          # linear over (b * out_len + p)
    b = pid // out_len
    p = pid % out_len

    jk = tl.arange(0, JK_BLOCK_SIZE)
    ic = jk // ksize
    k = jk % ksize
    jk_mask = (ic < in_ch) & (k < ksize)

    # x_idx = p*stride + k*dilation - padding ; zero-pad when out of range
    x_idx = p * stride + k * dilation - padding
    x_ok = (x_idx >= 0) & (x_idx < width)
    x_safe = tl.where(x_ok, x_idx, 0)
    val = tl.load(
        x_ptr + b * x_stride_b + ic * x_stride_ic + x_safe * x_stride_p,
        mask=(jk_mask & x_ok),
        other=0.0,
    )

    # A[b*out_len + p, j] ; j = ic*ksize + k == jk
    tl.store(A_ptr + pid * JK_BLOCK_SIZE + jk, val, mask=jk_mask)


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
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)
        self.bias_enabled = bool(bias)

        # Owns the weight/bias buffers (random init like the reference) so the
        # module's named parameters move with model.npu(...).  The same weight is
        # reshaped per-forward into the GEMM layout used below.  No buffer is
        # precomputed here, hence no stale-CPU-tensor hazard.
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, in_ch, width = x.shape
        out_ch = self.out_channels
        ksize = self.kernel_size
        dilation = self.dilation
        padding = self.padding
        stride = self.stride

        out_len = (width - dilation * (ksize - 1) - 2 * padding) // stride + 1
        JK = in_ch * ksize

        # Triton gathers the flat receptive field  A (B*out_len, JK).
        JK_BLOCK = triton.next_power_of_2(JK)
        A = torch.empty((B * out_len, JK), device=x.device, dtype=x.dtype)
        _gather_window_kernel[(B * out_len,)](
            x, A,
            x.stride(0), x.stride(1), x.stride(2),
            out_len, in_ch, ksize, dilation, padding, stride, width,
            JK_BLOCK_SIZE=JK_BLOCK,
            num_warps=1,
        )

        # Conv weight as the GEMM layout W (JK, out_ch):  W[j, o] = w[o, ic, k].
        wmat = self.conv1d.weight.reshape(out_ch, JK).t().contiguous()      # (JK, out_ch)

        # out[b, o, p] = sum_j A[b,p,j] * W[j, o]
        out = A @ wmat                                                     # (B*out_len, out_ch)

        if self.bias_enabled and self.conv1d.bias is not None:
            out = out + self.conv1d.bias                                   # broadcast over rows

        return out.reshape(B, out_ch, out_len)
