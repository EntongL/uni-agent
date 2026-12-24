import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    X, OUT,
    N, C, L,
    L_out,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    # Each program handles BLOCK_SIZE output positions along L for one (n, c)
    l_offsets = pid_l * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Base pointer for this (n, c) slice
    base_off = (pid_n * C + pid_c) * L

    # For kernel_size=2, stride=2: load 2 consecutive and average
    pos0 = l_offsets * STRIDE  # even positions
    pos1 = l_offsets * STRIDE + 1  # odd positions

    mask_l = l_offsets < L_out
    mask0 = mask_l & (pos0 < L)
    mask1 = mask_l & (pos1 < L)

    ptr0 = X + base_off + pos0
    ptr1 = X + base_off + pos1

    v0 = tl.load(ptr0, mask=mask0, other=0.0)
    v1 = tl.load(ptr1, mask=mask1, other=0.0)

    # Average of the two
    x = (v0 + v1) * 0.5

    # GELU using tanh approximation computed via exp:
    # GELU_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # tanh(u) = (exp(2u) - 1) / (exp(2u) + 1) = 1 - 2/(exp(2u)+1)
    # Alternative: tanh(u) = 1 - 2*sigmoid(-2u) where sigmoid(z)=1/(1+exp(z))
    # Let's use: tanh(u) = (exp(2u)-1)/(exp(2u)+1)
    # But for numerical stability with large |u|, use:
    #   if u >= 0: 1 - 2/(exp(2u)+1)
    #   if u < 0: -(1 - 2/(exp(-2u)+1))
    # Simpler: use sigmoid form
    # GELU_tanh(x) = x * sigmoid(1.5957691216057308 * (x + 0.0447147371051298 * x^3))
    # where sigmoid(z) = 1/(1+exp(-z))

    # Coefficient: sqrt(2) * sqrt(2/pi) = 2*sqrt(2/pi) = 1.5957691216057308
    C1: tl.constexpr = 1.5957691216057308
    C2: tl.constexpr = 0.0447147371051298

    x2 = x * x
    x3 = x2 * x
    inner = C1 * (x + C2 * x3)
    # sigmoid(inner) = 1 / (1 + exp(-inner))
    exp_neg = tl.exp(-inner)
    sig = 1.0 / (1.0 + exp_neg)
    gelu_out = x * sig

    out_mask = l_offsets < L_out
    out_base = (pid_n * C + pid_c) * L_out
    out_ptr = OUT + out_base + l_offsets
    tl.store(out_ptr, gelu_out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_size = 2
        self.stride = 2

    def forward(self, x):
        N, C, L = x.shape
        L_out = (L - self.kernel_size) // self.stride + 1
        out = torch.empty((N, C, L_out), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (N, C, triton.cdiv(L_out, BLOCK_SIZE))

        _avgpool1d_gelu_kernel[grid](
            x, out,
            N, C, L,
            L_out,
            KERNEL_SIZE=self.kernel_size,
            STRIDE=self.stride,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
