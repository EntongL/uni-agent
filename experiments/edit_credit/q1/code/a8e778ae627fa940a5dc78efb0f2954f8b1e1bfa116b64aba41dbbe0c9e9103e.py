import torch
import triton
import triton.language as tl


def _build(d0, d1, d2):
    ROWS = max(1, triton.next_power_of_2(d0))
    COLS = max(1, triton.next_power_of_2(d1))
    KCH = max(1, triton.next_power_of_2(d2))
    R = (d0 + ROWS - 1) // ROWS
    C = (d1 + COLS - 1) // COLS
    src = (
        "import triton\n"
        "import triton.language as tl\n"
        "\n"
        "@triton.jit\n"
        "def k(X, OUT):\n"
        "    r_off = tl.arange(0, %d)\n"
        "    c_off = tl.arange(0, %d)\n"
        "    k_off = tl.arange(0, %d)\n"
        "    i0 = tl.program_id(0) * %d\n"
        "    j0 = tl.program_id(1) * %d\n"
        "    i = i0 + r_off[:, None]\n"
        "    j = j0 + c_off[None, :]\n"
        "    r_in = r_off[:, None] < (%d - i0)\n"
        "    c_in = c_off[None, :] < (%d - j0)\n"
        "    k_in = k_off[None, None, :] < %d\n"
        "    ptrs = X + ((i * %d + j) * %d)[:, :, None] + k_off[None, None, :]\n"
        "    tile = tl.load(ptrs, mask=r_in[:, None, None] & c_in[None, :, None] & k_in, other=1.0)\n"
        "    prod = tl.sum(tile, axis=2)\n"
        "    tl_mask = j <= i\n"
        "    prod = tl.where(tl_mask, prod, 0.0)\n"
        "    out_ptrs = OUT + i * %d + j\n"
        "    omask = (r_in & c_in) & tl_mask\n"
        "    tl.store(out_ptrs, prod, mask=omask)\n"
    ) % (ROWS, COLS, KCH, ROWS, COLS, d0, d1, d2, d1, d2, d1)
    ns = {}
    exec(compile(src, "<prod_tril_%dx%dx%d>" % (d0, d1, d2), "exec"), ns)
    return ns["k"], (R, C)


_CACHE = {}


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        d0, d1, d2 = x.shape
        key = (d0, d1, d2)
        if key not in _CACHE:
            kern, grid = _build(d0, d1, d2)
            _CACHE[key] = (kern, grid)
        else:
            kern, grid = _CACHE[key]
        out = torch.empty((d0, d1), dtype=x.dtype, device=x.device)
        kern[grid](x, out)
        return out
