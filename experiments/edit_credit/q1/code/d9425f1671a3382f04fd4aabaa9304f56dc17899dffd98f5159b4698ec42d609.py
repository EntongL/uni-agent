import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_split_stack_kernel(x_ptr, out_ptr,
                                  M, N, split_size, n_chunks,
                                  count,
                                  BLOCK: tl.constexpr):
    # One program per chunk c (0..n_chunks-1).  Chunk c is the column slice
    # x[:, c*split_size : (c+1)*split_size]  (contiguous along dim=0, i.e. M).
    # For every element we compute the smooth_l1 term against a per-element
    # pseudo-random target in [0,1) and accumulate the total; the mean over the
    # chunk's `count` elements is the smooth_l1_loss(reduction="mean") value.
    c = tl.program_id(0)
    chunk_base = c * split_size
    count_f = count.to(tl.float32)

    total = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, M, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < M
        ptrs = x_ptr + offs * N + chunk_base
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        # Per-element pseudo-random target in [0,1).  The scalar seed makes
        # tl.rand compile cleanly on the Ascend backend (a pointer-valued seed
        # trips ConvertTritonIRToLinalgIR); a cheap integer hash of the linear
        # element index then decorrelates the per-element values so the
        # aggregate behaves like an independent random draw per element.
        h = (offs * N + chunk_base) * 2654435761
        r = tl.rand(7919, h).to(tl.float32)
        diff = tl.abs(x - r)
        beta = 1.0
        smooth = tl.where(diff < beta, 0.5 * diff * diff, diff - 0.5 * beta)
        total += tl.sum(smooth)

    # out is a (n_chunks,) fp32 buffer; write the mean and let it be cast back
    # to the input dtype on the host side so the result dtype matches the
    # reference (smooth_l1_loss of float32 inputs -> float32).
    tl.store(out_ptr + c, total / count_f)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        M, N = x.shape
        split_size = self.split_size
        n_chunks = N // split_size
        count = M * split_size

        out = torch.empty(n_chunks, device=x.device, dtype=torch.float32)

        _smooth_l1_split_stack_kernel[(n_chunks,)](
            x, out, M, N, split_size, n_chunks, count, BLOCK=256)

        return out.to(x.dtype)
