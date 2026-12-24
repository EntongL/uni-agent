import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_pos(v, e):
    # v > 0 scalar power via exp/log
    return tl.exp(e * tl.log(v))


@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr,
                                M, N, C, p,
                                eps):
    # x shape (M, N, C) contiguous.  y = transpose(x,0,1) -> (N, M, C)
    # F.normalize(y, p, dim=0): reduce over y's dim0 (size N, index n).
    # out[n, m, c] = x[m, n, c] / ( sum_{n'} |x[m, n', c]|^p )^(1/p)
    # group by (m, c), reduce over n.
    m = tl.program_id(0)
    c = tl.program_id(1)

    acc = 0.0
    for n in range(0, N):
        v = tl.load(x_ptr + (m * N + n) * C + c)
        av = tl.abs(v)
        acc += _pow_pos(av + eps, p)
    norm = _pow_pos(acc + eps, 1.0 / p)
    norm = tl.where(norm > eps, norm, 1.0)

    for n in range(0, N):
        v = tl.load(x_ptr + (m * N + n) * C + c)
        tl.store(out_ptr + (n * M + m) * C + c, v / norm)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        p = float(self.p)
        x = x.contiguous()
        M, N, C = x.shape
        out = torch.empty((N, M, C), dtype=x.dtype, device=x.device)
        grid = (M, C)
        _transpose_normalize_kernel[grid](x, out, M, N, C, p, 1e-12)
        return out
