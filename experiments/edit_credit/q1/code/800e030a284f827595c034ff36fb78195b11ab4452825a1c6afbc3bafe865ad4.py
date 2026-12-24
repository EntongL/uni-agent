import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_probe(X, W, Y, total, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    hw = total // C
    ch = offs // hw
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + ch, mask=mask)
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)
    out = tl.where(t > 0, t, w * t)
    tl.store(Y + offs, out, mask=mask)
    if pid == 0:
        tl.store(Y + 0, x)
        tl.store(Y + 1, w)
        tl.store(Y + 2, e)
        tl.store(Y + 3, t)
        tl.store(Y + 4, w * t)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.p = nn.Parameter(torch.ones(num_parameters))
        self._diag = False

    def forward(self, x):
        B, C, H, W = x.shape
        total = x.numel()
        X = x.contiguous()
        W = self.p.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        if not self._diag:
            self._diag = True
            P = torch.zeros(5, dtype=torch.float32, device=x.device)
            _diag_probe[(1,)](X, W, P, total, C, BLOCK_SIZE=BLOCK_SIZE)
            v = [float(P[i].item()) for i in range(5)]
            raise RuntimeError(
                f"PROBE x={v[0]} w={v[1]} tl_exp(2x)={v[2]} my_tanh={(v[2]-1)/(v[2]+1)} "
                f"torch_tanh={float(torch.tanh(torch.tensor(v[0])).item())} "
                f"expected_exp={float(torch.exp(torch.tensor(2.0*v[0])).item())}"
            )
        out = torch.empty_like(x)
        _diag_probe[grid](X, W, out, total, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
