import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels for a generic 1-D convolution (forward).
#
# Conv1d (torch convention):
#   out[b, o, p] = bias[o] + sum_{ic, k} w[o, ic, k] * x[b, ic, p + k]
#   (p runs over the valid (unpadded) output positions 0..out_len-1, where the
#    kernel offset inside x is k*dilation - padding)
#
# The weight tensor of nn.Conv1d is stored as (out_channels, in_channels,
# kernel_size) and the bias as (out_channels,).  We build a contiguous
# (in_channels, kernel_size, out_channels) "filter" buffer from the stored
# params at call time so the innermost kernel loop strides by 1 in the
# output-channel dimension (good for NPU vector loads).  No precomputed buffer
# is kept in __init__, so moving the module to the device (model.npu) can never
# leave stale CPU tensors behind.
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

    # input index into x for kernel offset k
    x_idx = p + k * dilation - padding
    x_ok = (x_idx >= 0) & (x_idx < width)
    x_safe = tl.where(x_ok, x_idx, 0)

    # ---- build the contiguous filter block (IC_BLOCK, K_BLOCK, OUT_BLOCK) ----
    # f[ic, k, oc] = w[oc, ic, k]   (oc is the fastest-varying axis)
    f = tl.load(
        w_ptr
        + oc[None, None, :] * w_stride_oc
        + ic[:, None, None] * w_stride_ic
        + k[None, :, None] * w_stride_k,
        mask=(ic_mask[:, None, None] & k_mask[None, :, None] & oc_mask[None, None, :]),
        other=0.0,
    )

    # ---- accumulate out[oc, p] = sum_{ic,k} w[oc,ic,k] * x[ic, p+k*dil-pad] ----
    x_base = x_ptr + b * x_stride_b + x_safe[None, :] * x_stride_p
    acc = tl.zeros((OUT_BLOCK_SIZE, K_BLOCK_SIZE, IC_BLOCK_SIZE), dtype=f.dtype)
    for ic_i in tl.range(0, IC_BLOCK_SIZE):
        x_row = tl.load(x_base + ic_i * x_stride_ic, mask=x_ok, other=0.0)  # (K,)
        f_slice = f[ic_i, :, :]                                             # (K, OUT)
        term = f_slice[:, None, :] * x_row[None, :, None]                   # (K, IC=1, OUT)
        acc += term

    out_val = tl.sum(tl.sum(acc, 2), 1)  # (OUT_BLOCK,)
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

        # Owns the weight/bias buffers (random init like the reference) so the
        # module's named parameters move with model.npu(...).  The actual
        # computation is done in Triton below; nn.Conv1d only hosts the buffers.
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def _build_filter(self, weight, out_dtype):
        # weight: (out_ch, in_ch, ksize) -> (in_ch, ksize, out_ch) contiguous
        w = weight.contiguous()
        filter_t = w.permute(1, 2, 0)
        filter_t = filter_t.contiguous().to(out_dtype)
        return filter_t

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

        fc = self._build_filter(weight, x.dtype).contiguous()
        fc_stride_oc = fc.stride(2)
        fc_stride_ic = fc.stride(0)
        fc_stride_k = fc.stride(1)

        out = torch.empty((B, out_ch, out_len), device=x.device, dtype=x.dtype)

        OUT_BLOCK = 64
        K_BLOCK = triton.next_power_of_2(ksize)
        IC_BLOCK = triton.next_power_of_2(in_ch)

        grid = (B, out_len, triton.cdiv(out_ch, OUT_BLOCK))
        _conv1d_forward_kernel[grid](
            x, fc, bias, out,
            x.stride(0), x.stride(1), x.stride(2),
            fc_stride_oc, fc_stride_ic, fc_stride_k,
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
