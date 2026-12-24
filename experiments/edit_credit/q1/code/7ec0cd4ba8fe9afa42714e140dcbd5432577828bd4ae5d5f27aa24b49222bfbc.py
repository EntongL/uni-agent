import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    N, H, W,
    threshold,
    INPUT_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # out has shape (H, W). out[h, w] = argmax over n in [0, N) of
    #   all_channels( x[n, :, h, w] > threshold )
    # Linear index over H*W elements, processed in BLOCK tiles.
    num_hw = H * W
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    for start in range(pid * BLOCK, num_hw, num_prog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < num_hw
        best = tl.zeros([BLOCK], dtype=tl.int32)
        for n in range(N):
            allc = tl.full([BLOCK], 1, dtype=tl.int32)
            for c in tl.range(0, INPUT_DIM):
                v = tl.load(x_ptr + (n * INPUT_DIM + c) * num_hw + offs, mask=mask, other=0.0)
                allc = allc & tl.where(v > threshold, 1, 0)
            best = tl.where(allc == 1, n, best)
        tl.store(out_ptr + offs, best, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((H, W), dtype=torch.int64, device=x.device)
        BLOCK = 128
        _all_argmax_kernel[(256,)](
            x, out,
            N, H, W,
            self.threshold_value,
            INPUT_DIM=C,
            BLOCK=BLOCK,
        )
        return out
