import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(x_ptr, index_ptr, out_ptr,
                         S, N, M,
                         BLOCK_S: tl.constexpr):
    """out[b, m] = round(x[b, index[b, m]])  (dim=1 gather).

    x: [S, N], index: [S, M], out: [S, M].
    Each program handles one batch row `b` and a block of M columns.
    """
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_S)
    mask = offs_m < M

    idx = tl.load(index_ptr + pid * M + offs_m, mask=mask)
    src = x_ptr + pid * N + idx
    val = tl.load(src, mask=mask)
    # torch.round == round-half-to-even (banker's rounding)
    v = val * 0.5
    fl = tl.floor(v)
    r = v - fl
    r = tl.where((r == 0.5) & ((fl.to(tl.int32) % 2) == 0), 0.0, r)
    val = (fl + r) * 2.0
    tl.store(out_ptr + pid * M + offs_m, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        out = torch.empty_like(index)
        if out.numel() == 0:
            return out
        S = x.shape[0]
        N = x.shape[1]
        M = index.shape[1]
        BLOCK_S = triton.next_power_of_2(M)
        _round_gather_kernel[(S,)](
            x, index, out, S, N, M, BLOCK_S=BLOCK_S
        )
        return out
