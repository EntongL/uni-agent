import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr, M: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    for base in range(0, n_elements, stride):
        offs = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=1.0)
        x = tl.abs(x)
        # shift up by M so y = x + M is large, then asymptotic series
        k = tl.arange(0, M)
        # 2D: [BLOCK, M]
        denom = x[:, None] + k[None, :]
        shift_sum = tl.sum(1.0 / denom, axis=1)  # [BLOCK]
        y = x + M
        inv = 1.0 / y
        inv2 = inv * inv
        psi_y = (tl.log(y) - 0.5 * inv - inv2 / 12.0
                 + (inv2 * inv2) / 120.0
                 - (inv2 * inv2 * inv2) / 252.0
                 + (inv2 * inv2 * inv2 * inv2) / 240.0)
        result = psi_y - shift_sum
        result = tl.where(mask, result, 0.0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 64
        M = 32
        grid = (256,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK, M=M,
                                  num_warps=4)
        return out
