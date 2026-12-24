import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_channel_kernel(x_ptr, out_ptr, channels, n_rows, ROWS: tl.constexpr, CBLK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r0 in range(pid * ROWS, n_rows, nprog * ROWS):
        rows = r0 + tl.arange(0, ROWS)
        rmask = rows < n_rows
        offs = tl.arange(0, CBLK)
        cmask = offs < channels
        ptrs = x_ptr + rows[:, None] * channels + offs[None, :]
        mask = rmask[:, None] & cmask[None, :]
        vals = tl.load(ptrs, mask=mask, other=float('-inf'))
        logv = tl.log2(vals.to(tl.float32))
        acc = tl.max(logv, axis=1)
        tl.store(out_ptr + rows, acc, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self._spatial = int(torch.tensor(self.input_shape[2:]).prod())
        self._out_shape = (self.input_shape[0],) + tuple(self.input_shape[2:])

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch = shape[0]
        channels = shape[1]
        x2 = x.permute(0, 2, 3, 1).contiguous()  # [batch, h, w, channels]
        x2 = x2.view(-1, channels)
        n_rows = x2.shape[0]
        out = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        CBLK = triton.next_power_of_2(channels)
        ROWS = 128
        grid = (256,)
        _log2_max_channel_kernel[grid](x2, out, channels, n_rows, ROWS=ROWS, CBLK=CBLK, num_warps=4)
        return out.view(self._out_shape)
