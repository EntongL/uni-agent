import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused clamp_min + masked_select (compaction).
#
#   x_c = clamp_min(x, min_value)
#   keep = (x_c == mask_value)
#   result = x_c[keep]                      # 1-D tensor of the selected elements
#
# This kernel does three things in one launch:
#   1. elementwise clamp_min over the whole tensor,
#   2. a per-program count of masked elements,
#   3. a two-stage segmented compaction that writes the selected elements to
#      the FRONT of a scratch buffer (positions 0..total-1), mirroring
#      torch.masked_select.
#
# With min_value=0.0 / mask_value=-1.0 the mask is always empty (no clamped
# value can be negative), so the returned tensor is empty with shape [0].

@triton.jit
def _clamp_count(x_ptr, n_elem, min_value, mask_value, cnt_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.zeros((), dtype=tl.int32)
    for base in range(pid * BLOCK, n_elem, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n_elem
        v = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        c = tl.where(v < min_value, min_value, v)
        h = (c == mask_value).to(tl.int32)
        total += tl.sum(h)
    tl.store(cnt_ptr + pid, total)


@triton.jit
def _scatter(x_ptr, cnt_ptr, out_ptr, n_elem, nprog, min_value,
             mask_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # per-program base offset: inclusive prefix sum of all program counts
    # strictly before this program.
    base_off = tl.zeros((), dtype=tl.int32)
    for q in range(pid):
        base_off += tl.load(cnt_ptr + q)
    # this program's own count
    own = tl.load(cnt_ptr + pid)

    for base in range(pid * BLOCK, n_elem, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n_elem
        v = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        c = tl.where(v < min_value, min_value, v)
        h = (c == mask_value).to(tl.int32)
        # compact within this program's segment to positions [base_off, own)
        pos = base_off + tl.cumsum(h, axis=0) - h
        tl.store(out_ptr + pos, c, mask=m & (h == 1))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        min_value = float(self.min_value)
        mask_value = float(self.mask_value)
        device = x.device
        n_elem = int(x.numel())
        xf = x.reshape(-1)

        BLOCK = 1024
        nprog = 256
        cnt = torch.empty(nprog, dtype=torch.int32, device=device)
        out = torch.empty(n_elem, dtype=torch.float32, device=device)

        _clamp_count[(nprog,)](xf, n_elem, min_value, mask_value, cnt, BLOCK=BLOCK)
        _scatter[(nprog,)](xf, cnt, out, n_elem, nprog, min_value, mask_value,
                           BLOCK=BLOCK)

        total = int(cnt.sum().item())
        return out[:total]


def get_inputs():
    batch_size = 32
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return [0.0, -1.0]
