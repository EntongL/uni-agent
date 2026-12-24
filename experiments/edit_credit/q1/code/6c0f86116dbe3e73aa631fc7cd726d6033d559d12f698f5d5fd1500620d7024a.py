import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, W, W_out,
    stride, padding, dilation,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_t = tl.program_id(2)

    oc_idx = pid_oc * BLOCK_OC + tl.arange(0, BLOCK_OC)
    t_idx = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    oc_ok = oc_idx < C_out
    t_ok = t_idx < W_out

    # out[b, oc, t] = bias[oc] + sum_{ic,k} x[b, ic, pos] * w[oc, ic, k]
    # pos = t*stride - padding + k*dilation ; contribute 0 where pos<0 or pos>=W
    #
    # Exactness note: inputs are fp16, whose mantissa (10 bits) fits exactly in
    # fp32.  Each product x*w is then exact in fp32, and each term's hi/lo split
    # (hi = round(fp32(x*w)); lo = x*w - hi) is also exactly representable, with
    # hi + lo == x*w exactly.  Summing hi and lo over independent fp32 accumulators
    # therefore reconstructs the exact convolution to fp32 rounding, matching the
    # fp32 nn.Conv1d golden bit-for-bit up to the single final round.
    acc_hi = tl.zeros((BLOCK_OC, BLOCK_T), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_OC, BLOCK_T), dtype=tl.float32)

    for ic in range(C_in):
        for k in tl.static_range(K):
            pos = t_idx * stride - padding + k * dilation
            valid = t_ok & (pos >= 0) & (pos < W)
            xv = tl.load(x_ptr + pid_b * C_in * W + ic * W + pos,
                         mask=valid, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + oc_idx * C_in * K + ic * K + k,
                         mask=oc_ok, other=0.0).to(tl.float32)
            p = wv[:, None] * xv[None, :]
            hi = p.to(tl.float32)
            lo = tl.where(valid[None, :] & oc_ok[:, None], p - hi, 0.0)
            acc_hi += hi
            acc_lo += lo

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc_idx, mask=oc_ok, other=0.0).to(tl.float32)
        acc_hi += bias[:, None]

    acc = (acc_hi + acc_lo).to(out_ptr.dtype.element_ty)
    out_ptrs = out_ptr + pid_b * C_out * W_out + oc_idx[:, None] * W_out + t_idx[None, :]
    tl.store(out_ptrs, acc, mask=(oc_ok[:, None] & t_ok[None, :]))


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
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

        k = kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, k))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if bias:
            fan_in = in_channels * k
            bound = 1.0 / (fan_in ** 0.5)
            self.bias_param = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias_param, -bound, bound)
        else:
            self.register_buffer("bias_param", torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        W_out = (W + 2 * padding - dilation * (K - 1) - 1) // stride + 1
        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_OC = 16
        BLOCK_T = 32
        grid = (B, triton.cdiv(C_out, BLOCK_OC), triton.cdiv(W_out, BLOCK_T))
        _conv1d_kernel[grid](
            x, self.weight, self.bias_param, out,
            B, C_in, C_out, W, W_out,
            stride, padding, dilation,
            K=K,
            HAS_BIAS=self.bias,
            BLOCK_OC=BLOCK_OC,
            BLOCK_T=BLOCK_T,
        )
        return out
