import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_2d_kernel(
    x_ptr,
    out_ptr,
    B,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * M
    obase = out_ptr + row * M

    # Pass 1: clamp to [0,1] and find row max
    row_max = tl.full((), float("-inf"), tl.float32)
    for start in tl.range(0, M, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < M
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))
        vals = tl.clamp(vals, 0.0, 1.0)
        row_max = tl.maximum(row_max, tl.max(vals))

    # Pass 2: log_softmax = clamp - max - log(sum(exp(clamp - max)))
    log_sum = tl.zeros((), tl.float32)
    for start in tl.range(0, M, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < M
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))
        vals = tl.clamp(vals, 0.0, 1.0)
        log_sum += tl.sum(tl.exp(vals - row_max))

    log_norm = row_max + tl.log(log_sum)

    for start in tl.range(0, M, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < M
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))
        vals = tl.clamp(vals, 0.0, 1.0)
        res = vals - log_norm
        tl.store(obase + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        B = x.size(0)
        x2d = x.view(B, -1)
        M = x2d.size(1)
        x2d = x2d.contiguous()
        out = torch.empty_like(x2d)

        BLOCK_SIZE = triton.next_power_of_2(M)
        _clamp_log_softmax_2d_kernel[(B,)](
            x2d,
            out,
            B,
            M,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(orig_shape)
