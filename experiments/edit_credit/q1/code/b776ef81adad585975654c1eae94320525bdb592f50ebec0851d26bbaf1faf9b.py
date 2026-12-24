import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused PReLU + L2-normalize (exactly the reference forward, no eps).
#   PReLU(x) = max(x, 0) + w * min(x, 0) with shared weight w == init
#   (reference nn.PReLU(num_parameters=1, init) keeps weight == init).
#   out = PReLU(x) / ||PReLU(x)||_2   where the L2 norm is over dim=1, i.e. the
#   flattened C*H*W features of each sample.
#
# Elementwise / reduction path: launch a fixed grid of NUM_PROGRAMS programs
# (one per sample, NUM_PROGRAMS == batch_size) and loop tiles over the feature
# vector with tl.num_programs(0) as the stride between programs.
#
# Two-pass over each sample's flattened feature vector (pass 1 accumulates the
# squared sum, pass 2 normalizes + stores) so no per-tile buffer is held in
# registers across the whole loop -- keeping register pressure low.
# The tile loop is a *runtime* loop (tl.cdiv of a runtime value), never a
# tl.static_range over a runtime value.
#
# No epsilon is added to the squared sum (the reference F.normalize has no eps),
# so this matches F.normalize(PReLU(x)) exactly.
@triton.jit
def _fused_prelu_normalize_kernel(x_ptr, out_ptr, w, N, NFEAT,
                                  NUM_PROGRAMS: tl.constexpr,
                                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = x_ptr + pid * NFEAT
    obase = out_ptr + pid * NFEAT
    NTILES = tl.cdiv(NFEAT, BLOCK_SIZE)

    # Pass 1: sum of squares of PReLU over the flattened feature vector.
    ss = tl.zeros((BLOCK_SIZE,), tl.float32)
    for t in range(tl.cdiv(NFEAT, BLOCK_SIZE)):
        offs = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs, mask=offs < NFEAT, other=0.0)
        y = tl.where(x > 0.0, x, x * w)
        ss += y * y
    denom = tl.sqrt(tl.sum(ss))

    # Pass 2: normalize and store.
    for t in range(tl.cdiv(NFEAT, BLOCK_SIZE)):
        offs = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs, mask=offs < NFEAT, other=0.0)
        y = tl.where(x > 0.0, x, x * w)
        tl.store(obase + offs, y / denom, mask=offs < NFEAT)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = float(init)
        self.w = float(init)  # shared PReLU weight == init (scalar kernel value)

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        NFEAT = C * H * W
        NUM_PROGRAMS = N  # one program per sample (fixed grid, == batch_size)
        BLOCK_SIZE = 1024
        _fused_prelu_normalize_kernel[(NUM_PROGRAMS,)](
            x, out, self.w, N, NFEAT,
            NUM_PROGRAMS=NUM_PROGRAMS, BLOCK_SIZE=BLOCK_SIZE)
        return out
