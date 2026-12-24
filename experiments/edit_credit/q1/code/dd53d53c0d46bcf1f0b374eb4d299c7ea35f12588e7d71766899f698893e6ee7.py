import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr,
                   N, S,
                   BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    acc = tl.zeros((BLOCK_S,), dtype=tl.int32)
    for i in range(0, N):
        xv = tl.load(x_ptr + i * S + offs_s, mask=mask_s, other=0.0)
        yv = tl.load(y_ptr + i * S + offs_s, mask=mask_s, other=0.0)
        eq = (xv == yv).to(tl.int32)
        acc += tl.sum(eq, axis=0)
    tl.store(out_ptr + offs_s, acc, mask=mask_s)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        N, S = x.shape
        out = torch.empty((S,), device=x.device, dtype=torch.int32)
        BLOCK_S = triton.next_power_of_2(S)
        grid = (triton.cdiv(S, BLOCK_S),)
        _eq_sum_kernel[grid](x, y, out, N, S, BLOCK_S=BLOCK_S)
        return out
