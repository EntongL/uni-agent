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
# For each output position p we form the (in_ch x ksize) receptive field
#   A[ic, k] = x[b, ic, p + k*dilation - padding]
# and read the stored weight (out_ch, in_ch, ksize) as B.  The convolution for
# one (b, p) is then
#   out[oc, p] = sum_{ic, k} B[oc, ic, k] * A[ic, k]
# evaluated with one 2D elementwise product (prod = A * B) plus a rank-2
# tl.sum over (in_ch, ksize) to collapse to (out_ch,).  Only tl.load,
# tl.arange, elementwise ops and rank-2 tl.sum are used.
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
    K_BLOCK_SIZE: tl.constexpr,
    IC_BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    p = tl.program_id(1)
    oc_base = tl.program_id(2) * OUT_BLOCK_SIZE

    oc = oc_base + tl.arange(0, OUT_BLOCK_SIZE)
    k = tl.arange(0, K_BLOCK_SIZE)
    ic = tl.arange(0, IC_BLOCK_SIZE)

    oc_mask = oc < out_len
    k_mask = k < ksize
    ic_mask = ic < in_ch

    # ---- A[ic, k] = x[b, ic, p + k*dilation - padding]  (in_ch x ksize) ----
    x_idx = p + k * dilation - padding
    x_ok = (x_idx >= 0) & (x_idx < width)
    x_safe = tl.where(x_ok, x_idx, 0)
    x_ptrs = (
        x_ptr
        + b * x_stride_b
        + ic[:, None] * x_stride_ic
        + x_safe[None, :] * x_stride_p
    )
    A = tl.load(x_ptrs, mask=(ic_mask[:, None] & x_ok[None, :]), other=0.0)  # (IC, K)

    # ---- B[oc, ic, k] = w[oc, ic, k]  (out_ch x in_ch x ksize) ----
    # (w[oc,ic,k] = w[ic,k] + oc*w_stride_oc;  w[ic,k] = w[k] + ic*w_stride_ic)
    w_ptrs = (
        w_ptr
        + (ic * w_stride_ic + k * w_stride_k)[:, :, None]
        + oc[None, None, :] * w_stride_oc
    )
    B = tl.load(w_ptrs, mask=(ic_mask[:, :, None] & k_mask[:, :, None] & oc_mask[None, None, :]), other=0.0)

    # ---- prod[oc, ic, k] = A[ic, k] * B[oc, ic, k];  out[oc] = sum over (ic,k) ----
    prod = A[None, :, :] * B                     # (OUT, IC, K)
    out_val = tl.sum(tl.sum(prod, 2), 1)         # (OUT,)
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

        OUT_BLOCK = 16
        K_BLOCK = triton.next_power_of_2(ksize)
        IC_BLOCK = triton.next_power_of_2(in_ch)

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
            K_BLOCK_SIZE=K_BLOCK,
            IC_BLOCK_SIZE=IC_BLOCK,
            num_warps=4,
        )
        return out
