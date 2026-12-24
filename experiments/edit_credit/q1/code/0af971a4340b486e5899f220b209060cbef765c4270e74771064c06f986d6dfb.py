import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernel for a generic 1-D convolution (forward).
#
# torch Conv1d convention:
#   out[b, o, p] = bias[o] + sum_{ic, k} w[o, ic, k] * x[b, ic, p + k*dilation - padding]
#
# For each output position p we flatten the (in_ch x ksize) receptive field into a
# 1-D vector A[j] = x[b, ic, p + k*dilation - padding] with j = ic*ksize + k, and we
# flatten the stored weight (out_ch, in_ch, ksize) into a 2-D matrix
#   W[j, oc] = w[oc, ic, k]        (j = ic*ksize + k)
# Then the convolution for one (b, p) is exactly the rank-2 contraction
#   out[oc, p] = sum_j A[j] * W[j, oc]
# computed with elementwise ops and a rank-2 tl.sum (no cross-rank broadcast).
#
# The weight/bias buffers live in a real nn.Conv1d (random init, like the
# reference) so they move with model.npu(...).  No buffer is precomputed in
# __init__, hence no stale-CPU-tensor hazard.
# ---------------------------------------------------------------------------


@triton.jit
def _conv1d_forward_kernel(
    x_ptr,            # (B, in_ch, width)
    w_ptr,            # (out_ch, in_ch, ksize)   stored nn.Conv1d weight
    b_ptr,            # (out_ch,)                bias
    out_ptr,          # (B, out_ch, out_len)
    x_stride_b,
    x_stride_ic,
    x_stride_p,
    w_stride_oc,
    w_stride_ic,
    w_stride_k,
    b_stride_oc,
    out_stride_b,
    out_stride_oc,
    out_stride_p,
    in_ch,
    ksize,
    dilation,
    padding,
    width,
    out_len,
    HAS_BIAS,
    OUT_BLOCK_SIZE: tl.constexpr,
    JK_BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    p = tl.program_id(1)
    oc_base = tl.program_id(2) * OUT_BLOCK_SIZE

    oc = oc_base + tl.arange(0, OUT_BLOCK_SIZE)          # (OUT,)
    jk = tl.arange(0, JK_BLOCK_SIZE)                      # (J,)  j = ic*ksize + k

    oc_mask = oc < out_len

    ic = jk // ksize                                      # (J,)
    k = jk % ksize                                        # (J,)
    jk_mask = (ic < in_ch) & (k < ksize)

    # ---- A[j] = x[b, ic, p + k*dilation - padding]  (J,) ----
    x_idx = p + k * dilation - padding
    x_ok = (x_idx >= 0) & (x_idx < width)
    x_safe = tl.where(x_ok, x_idx, 0)
    A = tl.load(
        x_ptr + b * x_stride_b + ic * x_stride_ic + x_safe * x_stride_p,
        mask=(jk_mask & x_ok),
        other=0.0,
    )                                                    # (J,)

    # ---- W[jk, oc] = w[oc, ic, k]  (J x OUT) ----
    # w[oc, ic, k] = w[ic, k] + oc * w_stride_oc ;  w[ic, k] = w[k] + ic * w_stride_ic
    W = tl.load(
        w_ptr
        + (ic * w_stride_ic + k * w_stride_k)[:, None]
        + oc[None, :] * w_stride_oc,
        mask=(jk_mask[:, None] & oc_mask[None, :]),
        other=0.0,
    )                                                    # (J, OUT)

    # ---- out[oc, p] = sum_j A[j] * W[j, oc] ----
    prod = A[:, None] * W                                # (J, OUT)
    out_val = tl.sum(prod, 0)                            # (OUT,)
    out_val = out_val.to(out_ptr.dtype.element_ty)

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc * b_stride_oc, mask=oc_mask, other=0.0)
        out_val = out_val + bias

    out_ptrs = out_ptr + b * out_stride_b + oc[:, None] * out_stride_oc + p * out_stride_p
    tl.store(out_ptrs, out_val[:, None], mask=oc_mask[:, None])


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

        # Hosts the weight/bias buffers (random init like the reference) so the
        # module's named parameters move with model.npu(...).  The actual
        # computation is done in Triton below; nn.Conv1d only owns the buffers.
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

        weight = self.conv1d.weight
        bias = self.conv1d.bias if self.bias_enabled else None

        # keep contiguous weight/bias on the device (cheap, shape-preserving)
        weight = weight.contiguous()
        if bias is not None:
            bias = bias.contiguous()

        out = torch.empty((B, out_ch, out_len), device=x.device, dtype=x.dtype)

        OUT_BLOCK = 64
        JK_BLOCK = triton.next_power_of_2(in_ch * ksize)

        grid = (B, out_len, triton.cdiv(out_ch, OUT_BLOCK))
        _conv1d_forward_kernel[grid](
            x, weight, bias, out,
            x.stride(0), x.stride(1), x.stride(2),
            weight.stride(0), weight.stride(1), weight.stride(2),
            (bias.stride(0) if bias is not None else 1),
            out.stride(0), out.stride(1), out.stride(2),
            in_ch, ksize, dilation, padding, width, out_len,
            self.bias_enabled,
            OUT_BLOCK_SIZE=OUT_BLOCK,
            JK_BLOCK_SIZE=JK_BLOCK,
            num_warps=4,
        )
        return out
