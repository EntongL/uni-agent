import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr, out_ptr,
    B, H, W,
    cond,
    si, sj,
    N,
    BLOCK_W: tl.constexpr,
):
    # Large elementwise tensor: fixed grid of 256 programs, each loops tiles.
    # Flat element e = b*H*W + i*W + j  (b in [0,B), i in [0,H), j in [0,W))
    #   out[b][i][j] = max(x[(b - si) % B][(i - sj) % H][j], cond)
    nprog = tl.num_programs(0)
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_W)

    for start in range(pid, N, nprog):
        idx = start + offs
        m = idx < N
        b = idx // (H * W)          # true batch index
        r = (idx // W) % H          # true spatial row in [0, H)
        c = idx % W                 # spatial col in [0, W)

        b_ = (b - si) % B
        r_ = (r - sj) % H

        in_idx = (b_ * H + r_) * W + c
        v = tl.load(x_ptr + in_idx, mask=m)
        v = tl.maximum(v, cond)
        tl.store(out_ptr + idx, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        # Mirror the reference exactly: store the raw init inputs (no cast),
        # so they carry the same device/dtype/shape the reference uses.
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        # Pass the raw init tensors directly into Triton (mirrors reference).
        cond = self.condition_tensor
        si = self.shift[0]
        sj = self.shift[1]
        out = torch.empty_like(x)
        N = B * H * W
        grid = (256,)
        BLOCK_W = triton.next_power_of_2(W)
        _where_roll_kernel[grid](
            x, out, B, H, W,
            cond, si, sj,
            N,
            BLOCK_W=BLOCK_W,
        )
        return out
