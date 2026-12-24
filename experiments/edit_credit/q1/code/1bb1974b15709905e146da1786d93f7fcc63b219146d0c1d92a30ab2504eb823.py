import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_add_kernel(x_ptr, out_ptr, params_ptr, N, P, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    acc = s
    col = offs % N
    for i in range(P):
        p = tl.load(params_ptr + i * N + col, mask=mask)
        acc += p
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_list):
        super().__init__()
        self.param_list = nn.ParameterList(param_list)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        P = len(self.param_list)
        params = torch.stack([p.reshape(-1) for p in self.param_list])
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _sign_add_kernel[grid](
            x, out, params, N, P, BLOCK=BLOCK,
        )
        return out
