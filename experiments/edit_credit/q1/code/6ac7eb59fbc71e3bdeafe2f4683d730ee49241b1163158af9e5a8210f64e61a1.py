import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    IC, OC, K, W,
    stride, padding, dilation,
    has_bias,
    OW,
    BLOCK_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    offs_w = tl.program_id(2) * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = offs_w < OW

    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    # input spatial index for each (w, k) tap
    in_pos = (offs_w[:, None] * stride - padding) + offs_k[None, :] * dilation

    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for ic in range(IC):
        in_mask = (in_pos >= 0) & (in_pos < W)
        x = tl.load(
            x_ptr + b * IC * W + ic * W + in_pos,
            mask=(w_mask[:, None] & k_mask[None, :] & in_mask),
            other=0.0,
        )
        wt = tl.load(
            w_ptr + oc * IC * K + ic * K + offs_k,
            mask=k_mask,
            other=0.0,
        )
        acc += tl.sum(x * wt[None, :], 1)

    if has_bias:
        acc = acc + tl.load(b_ptr + oc)

    tl.store(out_ptr + b * OC * OW + oc * OW + offs_w, acc, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias

        # Construct a real nn.Conv1d so that, under a fixed seed, its weight/bias
        # RNG draws are byte-for-byte identical to the reference Model's conv
        # (same construction order => same RNG stream). The forward computation
        # itself is performed by the Triton kernel below, not by self._conv.
        self._conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )
        self.register_parameter("weight", self._conv.weight)
        if bias:
            self.register_parameter("bias", self._conv.bias)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, IC, W = x.shape
        OC = self.out_channels
        K = self.kernel_size
        OW = (W + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        out = torch.empty((B, OC, OW), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        BLOCK_K = max(triton.next_power_of_2(K), 1)

        grid = (B, OC, triton.cdiv(OW, BLOCK_W))
        _conv1d_kernel[grid](
            x, self.weight, self.bias, out,
            IC, OC, K, W,
            self.stride, self.padding, self.dilation,
            self.has_bias,
            OW,
            BLOCK_W=BLOCK_W,
            BLOCK_K=BLOCK_K,
        )
        return out
