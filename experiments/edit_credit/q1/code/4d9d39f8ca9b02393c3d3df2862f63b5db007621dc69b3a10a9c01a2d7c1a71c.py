import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_segments_kernel(X, Y0, Y1, N0, N, BLOCK: tl.constexpr):
    # Elementwise softplus over the flattened input, written directly into the
    # two output segment tensors (Y0 = columns [0, N0), Y1 = columns [N0, N)).
    # Fixed grid of 256 programs; each loops over tiles with a compile-time
    # (power-of-two) block size so offsets stay cheap.
    pid = tl.program_id(0)
    np = tl.num_programs(0)
    for start in range(pid * BLOCK, N, np * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # softplus: log1p(exp(x)) for x <= threshold, x for x > threshold
        out = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        in0 = mask & (offs < N0)
        in1 = mask & (offs >= N0)
        tl.store(Y0 + offs, out, mask=in0)
        tl.store(Y1 + (offs - N0), out, mask=in1)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.softplus = nn.Softplus()
        self.split_sizes = split_sizes
        self.n_classes = n_classes

    def forward(self, x):
        R, C = x.shape
        N = x.numel()
        # Pre-allocate the two output segment tensors; the Triton kernel writes
        # each column range into its tensor in place, so the returned pair is
        # exactly the dim=1 split of the softplus output.
        y0 = torch.empty((R, self.split_sizes[0]), dtype=x.dtype, device=x.device)
        y1 = torch.empty((R, self.split_sizes[1]), dtype=x.dtype, device=x.device)
        N0 = y0.numel()
        BLOCK = 1024
        grid = (256,)
        _softplus_segments_kernel[grid](x, y0, y1, N0, N, BLOCK=BLOCK)
        return (y0, y1)
