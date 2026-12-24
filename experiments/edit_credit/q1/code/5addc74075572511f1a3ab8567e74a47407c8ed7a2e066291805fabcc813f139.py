import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, w_ptr, out_ptr,
                      N, C, BLOCK_SIZE, NS):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE

    for i in tl.range(0, NS):
        offs = base + i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        xf = tl.load(x_ptr + offs, mask=mask, other=0.0)
        e = tl.exp(xf)
        c = (offs // C) % C
        w = tl.load(w_ptr + c, mask=mask, other=0.0)
        res = tl.maximum(e, e * w)
        tl.store(out_ptr + offs, res, mask=mask)


def _next_pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        w = self.prelu.weight
        out = torch.empty_like(x)
        N = x.numel()
        C = w.shape[0]

        CP = _next_pow2(C)
        if CP > 1024:
            CP = 1024
        if CP > N:
            CP = _next_pow2(N)
        CP = max(CP, 1)

        NS = (N + CP - 1) // CP
        if NS > 256:
            NS = 256
        NS = max(NS, 1)

        _exp_prelu_kernel[(256,)](
            x, w, out, N, C, CP, NS,
        )
        return out
