import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_fw(XP, OP, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK_SIZE
    start = pid * BLOCK_SIZE
    for off in tl.range(start, total, step):
        idx = off + tl.arange(0, BLOCK_SIZE)
        m = idx < total
        xv = tl.load(XP + idx, mask=m, other=0.0)
        lv = tl.log(xv)
        out_v = lv != lv
        tl.store(OP + idx, out_v, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        xc = x.contiguous()
        total = xc.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _log_isnan_fw[(256,)](xc, out, total, BLOCK_SIZE=128)
        return out
