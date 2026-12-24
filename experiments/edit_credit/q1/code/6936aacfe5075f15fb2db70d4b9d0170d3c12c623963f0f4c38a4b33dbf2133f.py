import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(Xp, Op,
                      ROWS, COLS,
                      BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    base = Xp + row * COLS

    anyval = tl.zeros((), dtype=tl.int1)
    for c0 in tl.range(0, COLS, BLOCK_COLS):
        cols = c0 + tl.arange(0, BLOCK_COLS)
        mask = cols < COLS
        x = tl.load(base + cols, mask=mask, other=0.0)
        nz = (x != 0)
        anyval = anyval | (tl.max(tl.where(mask, nz, 0), 0) == 1)

    r = tl.where(anyval, 1.0, 0.0).to(tl.float32)
    real = r * tl.cos(r)
    imag = r * tl.sin(r)

    op = Op + row * 2
    tl.store(op, real)
    tl.store(op + 1, imag)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def _block_cols(self, red):
        bc = triton.next_power_of_2(int(red))
        if bc < 1:
            bc = 1
        if bc > 4096:
            bc = 4096
        return bc

    def forward(self, x):
        xd = x.movedim(self.input_size, -1).contiguous()
        red = int(xd.shape[-1])
        lead = xd.numel() // red
        xf = xd.reshape(lead, red)
        buf = torch.empty((lead * 2,), device=x.device, dtype=torch.float32)
        BC = self._block_cols(red)
        grid = (lead,)
        _any_polar_kernel[grid](xf, buf, lead, red, BLOCK_COLS=BC)
        cp = buf.view(torch.complex64)
        outshape = list(xd.shape)
        del outshape[-1]
        cp = cp.reshape(outshape)
        return cp
