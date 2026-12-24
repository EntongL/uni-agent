import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        N, C, W, M, total_out,
                        BLOCK: tl.constexpr):
    # Fixed grid of 256 programs, loop over tiles
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total_out = B * M * C * W
    # We process the output in a flattened manner
    # out[b, m, c, w] = x[b, idx[b,m,c,w], c, w] * 2
    # Flatten index: b*(M*C*W) + m*(C*W) + c*W + w
    # For a given flat output index f:
    #   b = f // (M*C*W)
    #   rem = f % (M*C*W)
    #   m = rem // (C*W)
    #   rem2 = rem % (C*W)
    #   c = rem2 // W
    #   w = rem2 % W
    #   idx = idx_ptr[b*(M*C*W) + m*(C*W) + c*W + w]
    #   val = x_ptr[b*(N*C*W) + idx*(C*W) + c*W + w]
    #   out = val * 2

    MCW = M * C * W  # elements per batch
    CW = C * W       # elements per (b, m)

    for tile_start in range(pid * BLOCK, total_out, num_progs * BLOCK):
        offs = tile_start + tl.arange(0, BLOCK)
        mask = offs < total_out
        b = offs // MCW
        rem = offs % MCW
        m = rem // CW
        rem2 = rem % CW
        c = rem2 // W
        w = rem2 % W
        # load index
        idx = tl.load(idx_ptr + offs, mask=mask, other=0)
        # load x value: x[b, idx, c, w]
        x_offset = b * (N * C * W) + idx * (C * W) + c * W + w
        val = tl.load(x_ptr + x_offset, mask=mask, other=0)
        result = val * 2.0
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty_like(indices, dtype=x.dtype)
        B, N, C, W = self.input_shape
        M = self.index_shape[1]
        total_out = B * M * C * W
        BLOCK = 4096
        _mul_gather_kernel[(256, 1, 1)](
            x, indices, out,
            N, C, W, M, total_out,
            BLOCK=BLOCK,
        )
        return out
