import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(x_ptr, out_ptr, N, TAIL, BLOCK: tl.constexpr):
    # x shape: [B, N, ...TAIL]; flip along dim 1 (N)
    # out[b, n, t] = softplus(x[b, N-1-n, t])
    pid = tl.program_id(0)
    b = pid // TAIL
    t = pid % TAIL
    offs_n = tl.arange(0, BLOCK)
    mask = offs_n < N
    x = tl.load(x_ptr + (b * N + (N - 1 - offs_n)) * TAIL + t, mask=mask, other=0.0)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + (b * N + offs_n) * TAIL + t, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        B, N = shape[0], shape[1]
        TAIL = 1
        for s in shape[2:]:
            TAIL *= s
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        grid = (B * TAIL,)
        _softplus_flip_kernel[grid](x, out, N, TAIL, BLOCK=BLOCK)
        return out
