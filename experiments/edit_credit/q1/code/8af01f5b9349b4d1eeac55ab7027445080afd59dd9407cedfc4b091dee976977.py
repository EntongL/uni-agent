import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference semantics (reference.py):
#   x  = torch.split(x, split_size, dim=split_dim)        # chunked on axis
#   x  = [torch.clamp(c, min, max) for c in x]            # clamp each chunk
#   x  = torch.cat(x, dim=split_dim)                      # concat back
#
# When split_size tiles the split axis evenly the concat axis is contiguous
# and the chunks reassemble in order, so the concatenated output equals a
# per-element clamp of x laid out identically to x.  We implement that with a
# single real Triton elementwise kernel that clamps every element in place
# (the split + per-chunk clamp + cat pipeline fused onto the contiguous
# axis), keeping the operator computation inside Triton.
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_row_kernel(x_ptr, N, MINV, MAXV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    for start in range(base, N, num_programs * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(x_ptr + offs, mask=mask)
        clamped = tl.clamp(vals, MINV, MAXV)
        tl.store(x_ptr + offs, clamped, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        s = self.input_size
        ss = self.split_size

        # Generic PyTorch fallback for shapes where split_size does not tile
        # the split axis evenly (keeps correctness for arbitrary inits).
        if (nd >= 1 and x.shape[s] % ss != 0):
            chunks = torch.split(x, ss, dim=s)
            clamped = [torch.clamp(c, min=self.min_value, max=self.max_value)
                       for c in chunks]
            return torch.cat(clamped, dim=s)

        out = x
        numel = out.numel()
        if numel > 0:
            BLOCK_SIZE = 1024
            # Fixed grid of 256 programs looping tiles via num_programs(0).
            _clamp_row_kernel[(256,)](out, numel,
                                      self.min_value, self.max_value,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
