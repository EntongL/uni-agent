import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr,
    out_ptr,
    cnt_ptr,
    total,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program owns one flat element: no in-block ordering and no
    # cross-program scan, so the compaction is exact on any backend.
    pid = tl.program_id(0)
    x = tl.load(x_ptr + pid)
    x = tl.maximum(x, min_value)
    sel = x == mask_value
    if sel:
        c = tl.atomic_add(cnt_ptr, 1, sem="acq_rel")
        tl.store(out_ptr + c, x)
    tl.store(cnt_ptr + 1, tl.sum(sel.to(tl.int32)))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total = x.numel()
        if total == 0:
            return x.new_empty((0,))
        out = torch.empty_like(x)
        state = torch.zeros(2, dtype=torch.int32, device=x.device)
        _clamp_min_masked_select_kernel[(total,)](
            x,
            out,
            state,
            total,
            self.min_value,
            self.mask_value,
            BLOCK_SIZE=1,
        )
        n = int(state[1].item())
        return out[:n]
