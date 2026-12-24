import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT,
                        N_S, N_HW,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // N_HW
    hw = pid % N_HW

    base = X + b * N_S * N_HW + hw

    # Pass 1: sum and sum-of-squares over all S channels (loop full channels).
    xsum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    xsum2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for s in range(N_S):
        xs = tl.load(base + s * N_HW + tl.arange(0, BLOCK_SIZE)).to(tl.float32)
        xsum += xs
        xsum2 += xs * xs

    mean = xsum / N_S
    m2 = xsum2 / N_S - mean * mean
    var = m2 * N_S / (N_S - 1)  # torch.std default: unbiased (Bessel) variance

    # Pass 2: write out[b, s, hw] = x[b, s, hw] + var
    for s in range(N_S):
        xs = tl.load(base + s * N_HW + tl.arange(0, BLOCK_SIZE))
        tl.store(OUT + b * N_S * N_HW + s * N_HW + tl.arange(0, BLOCK_SIZE),
                 xs + var.to(xs.dtype))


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
        grid = (B * N_HW,)
        _std_addcmul_kernel[grid](x, out, S, N_HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
