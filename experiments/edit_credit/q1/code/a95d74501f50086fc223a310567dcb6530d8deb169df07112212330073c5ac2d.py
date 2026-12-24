import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT,
                        B, S, H, W, N_HW,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // N_HW
    hw = pid % N_HW
    ws = tl.arange(0, BLOCK_SIZE)

    # Pass 1: sample (Bessel) variance over dim S for this (b, h, w).
    # All values are scalars; no per-element index math inside the loops.
    xsum = 0.0
    xsum2 = 0.0
    for s in range(S):
        xs = tl.load(X + b * S * N_HW + s * N_HW + hw + ws).to(tl.float32)
        xsum += tl.sum(xs)
        xsum2 += tl.sum(xs * xs)

    mean = xsum / S
    m2 = xsum2 / S - mean * mean
    var = m2 * S / (S - 1)  # torch.std default: unbiased (Bessel) variance

    # Pass 2: out[b, s, h, w] = x[b, s, h, w] + var
    for s in range(S):
        xs = tl.load(X + b * S * N_HW + s * N_HW + hw + ws)
        tl.store(OUT + b * S * N_HW + s * N_HW + hw + ws, xs + var.to(xs.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        N_HW = H * W
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(W)
        grid = (N_HW,)  # one program per (h, w); B*S looped inside
        _std_addcmul_kernel[grid](x, out, B, S, H, W, N_HW,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
