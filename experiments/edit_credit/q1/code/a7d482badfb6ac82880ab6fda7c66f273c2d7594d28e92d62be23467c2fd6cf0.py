import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(
    x_ptr,
    out_ptr,
    N, H, W,
    shift0, shift1,
    ROWS_PER_PROG,
    WBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    # row-major index of first row handled by this program
    r0 = pid * ROWS_PER_PROG
    rN = tl.minimum(r0 + ROWS_PER_PROG, N * H)

    offs = tl.arange(0, WBLOCK)

    for r in range(r0, rN):
        b = r // H
        h = r % H

        sb = (b - shift0) % N
        sh = (h + shift1) % H

        src_base = x_ptr + (sb * H + sh) * W
        dst_base = out_ptr + (b * H + h) * W

        val = tl.load(src_base + offs)
        tl.store(dst_base + offs, val)


def _launch(x, shift0, shift1, out):
    N, H, W = x.shape
    ROWS_PER_PROG = 128
    grid = (triton.cdiv(N * H, ROWS_PER_PROG),)
    _roll2d_kernel[grid](x, out, N, H, W, shift0, shift1, ROWS_PER_PROG, WBLOCK=W)


def _flatten_shift(s):
    """Recursively flatten any nesting of ints / tensors / lists / tuples into a
    flat list of python ints. Returns [] on failure."""
    out = []

    def rec(v):
        if torch.is_tensor(v):
            for e in v.detach().cpu().numpy().flatten().tolist():
                rec(e)
            return
        if isinstance(v, (bool, int, float)):
            out.append(int(v))
        elif isinstance(v, (list, tuple)):
            for e in v:
                rec(e)
        else:
            out.append(int(v))

    try:
        rec(s)
    except Exception:
        return []
    return out


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        items = _flatten_shift(self.shift)
        if len(items) >= 2:
            shift0, shift1 = int(items[0]), int(items[1])
        elif len(items) == 1:
            shift0 = shift1 = int(items[0])
        else:
            shift0 = shift1 = 0

        if shift0 == 0 and shift1 == 0:
            return x.clone()

        out = torch.empty_like(x)
        _launch(x, shift0, shift1, out)
        return out


batch_size = 16
height = 128
width = 256
shift = (1, -2)


def get_inputs():
    x = torch.randn(batch_size, height, width)
    return [x]


def get_init_inputs():
    return [shift]
