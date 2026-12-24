import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(X, Y, Out,
                   R, C,
                   R_PER: tl.constexpr,
                   BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * R_PER + tl.arange(0, R_PER)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_base = offs_r[:, None]
    c_base = offs_c[None, :]

    acc = tl.zeros((R_PER, BLOCK_C), dtype=tl.int32)
    for i in range(0, R, R_PER):
        cur_r = r_base + i
        mask = (cur_r < R) & (c_base < C)
        ptrs = X + cur_r * C + c_base
        xv = tl.load(ptrs, mask=mask, other=0.0)
        yv = tl.load(Y + cur_r * C + c_base, mask=mask, other=0.0)
        acc += (xv == yv).to(tl.int32)

    res = tl.sum(acc, 0)
    res = tl.reshape(res, (BLOCK_C,))
    mask_c = offs_c < C
    out_ptrs = Out + offs_c
    tl.store(out_ptrs, res, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        R, C = x.shape
        out = torch.empty((C,), device=x.device, dtype=torch.int64)

        BLOCK_C = max(16, triton.next_power_of_2(C))
        R_PER = max(1, triton.next_power_of_2(R))
        grid = (triton.cdiv(R, R_PER), triton.cdiv(C, BLOCK_C))

        _eq_sum_kernel[grid](x, y, out, R, C, R_PER=R_PER, BLOCK_C=BLOCK_C)
        return out
