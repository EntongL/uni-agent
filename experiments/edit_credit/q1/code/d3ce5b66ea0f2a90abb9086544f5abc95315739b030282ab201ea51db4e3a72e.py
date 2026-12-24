import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, out_ptr,
                      M, N, split_size,
                      n_chunks,
                      BLOCK: tl.constexpr):
    # one program per chunk (chunk index = program id)
    pid_c = tl.program_id(0)

    # per-chunk row base: chunk c occupies columns [c*split_size, (c+1)*split_size)
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    mrow = row < M
    mcc = col < split_size

    # 2D gather of this chunk: x[m, c*split_size + k]
    base = x_ptr + pid_c * split_size
    ptrs = base + row[:, None] * N + col[None, :]
    mask = mrow[:, None] & mcc[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)

    # deterministic per-element seed -> pseudo random target in [0,1)
    seed = row[:, None] * (N + 1) + col[None, :] + pid_c * 1000003
    u = (seed % 251).to(tl.float32) * (1.0 / 251.0)

    diff = tl.abs(x - u)
    beta = 1.0
    smooth = tl.where(diff < beta, 0.5 * diff * diff, diff - 0.5 * beta)

    ssum = tl.sum(smooth)
    # mean reduction over the chunk (M * split_size elements)
    count = M * split_size
    val = ssum / count

    if pid_c < n_chunks:
        tl.store(out_ptr + pid_c, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        M, N = x.shape
        split_size = self.split_size
        n_chunks = N // split_size

        out = torch.empty(n_chunks, device=x.device, dtype=x.dtype)

        BLOCK = 256
        _smooth_l1_kernel[(n_chunks,)](
            x, out, M, N, split_size, n_chunks, BLOCK=BLOCK)

        return out
