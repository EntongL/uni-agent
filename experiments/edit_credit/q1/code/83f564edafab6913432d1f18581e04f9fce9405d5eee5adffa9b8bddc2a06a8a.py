import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_v2(x_ptr, out_ptr, N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr, N3: tl.constexpr):
    pid = tl.program_id(0)
    NUM_PROGS: tl.constexpr = 256

    total_pairs = N0 * N2
    pairs_per_prog = total_pairs // NUM_PROGS

    for p in range(pid * pairs_per_prog, (pid + 1) * pairs_per_prog):
        b = p // N2
        i = p % N2

        TILE3: tl.constexpr = 64
        for j0 in range(0, N3, TILE3):
            j = j0 + tl.arange(0, TILE3)
            c = tl.arange(0, N1)
            addr = (b * N1 + c)[:, None] * N2 * N3 + i * N3 + j[None, :]
            vals = tl.load(x_ptr + addr)  # [N1, TILE3] = [128, 64]
            result = tl.log2(tl.max(vals, axis=0))  # [TILE3]
            tl.store(out_ptr + b * N2 * N3 + i * N3 + j, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        s = x.shape
        out = torch.empty((s[0], 1, s[2], s[3]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_v2[grid](x, out, s[0], s[1], s[2], s[3])
        return out
