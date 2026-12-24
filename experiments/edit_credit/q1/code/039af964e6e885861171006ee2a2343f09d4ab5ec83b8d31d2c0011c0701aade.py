import torch
import triton
import triton.language as tl


def _emit_net(v, cmp):
    lines = []
    for (a, b) in cmp:
        lines.append('if v[%d] > v[%d]:' % (a, b))
        lines.append('    t = v[%d]; v[%d] = v[%d]; v[%d] = t' % (a, a, b, b))
    return '\n'.join(lines)


def _emit_ins(v):
    lines = []
    for k in range(1, 8):
        for j in range(k - 1, -1, -1):
            lines.append('if v[%d] < v[%d]:' % (k, j))
            lines.append('    t = v[%d]; v[%d] = v[%d]; v[%d] = t' % (k, k, j, j))
    return '\n'.join(lines)


CMP = [
    (1, 0), (3, 2), (5, 4), (7, 6),
    (2, 0), (6, 4),
    (1, 0), (3, 2), (5, 4), (7, 6),
    (4, 0), (6, 2),
    (3, 1), (7, 5),
    (4, 2), (6, 4),
    (5, 3), (7, 5),
    (6, 4),
]


def _emit_loads(srcb, v):
    L = []
    for r in range(8):
        L.append('%s = tl.load(%s + %d * Dstride)' % (v[r], srcb, r))
    return '\n'.join(L)


def _emit_stores(dstb, v):
    S = []
    for r in range(8):
        S.append('tl.store(%s + %d * Dstride, %s)' % (dstb, r, v[r]))
    return '\n'.join(S)


def _emit_body(v, R):
    net = _emit_net(v, CMP[:R * (R - 1) // 2])
    ins = _emit_ins(v)
    return net + '\n' + ins


# ---------------- build the full @triton.jit source ----------------
src_lines = [
    "import triton",
    "import triton.language as tl",
    "",
    "@triton.jit",
    "def _ri_sort_kernel(X, Y, Dstride, R):",
    "    i = tl.program_id(0)",
    "    e = tl.program_id(1)",
    "    srcb = X + R * i * Dstride + e",
    "    dstb = Y + R * i * Dstride + e",
]

V = ['v%d' % k for k in range(8)]
LOADS = _emit_loads('srcb', V)
STORES = _emit_stores('dstb', V)

src_lines.append(LOADS)
src_lines.append("")
src_lines.append("if R == 1:")
for ln in STORES.split('\n'):
    src_lines.append('    ' + ln)
for R in range(2, 9):
    src_lines.append("elif R == %d:" % R)
    for ln in _emit_body(V, R).split('\n'):
        src_lines.append('    ' + ln)
    src_lines.append("")
    for ln in STORES.split('\n'):
        src_lines.append('    ' + ln)
src_lines.append("")

KERNEL_SRC = '\n'.join(src_lines)
_ns = {}
exec(KERNEL_SRC, _ns)
_ri_sort_kernel = _ns['_ri_sort_kernel']


def _launch(x, R, D):
    shape = list(x.shape)
    nd = len(shape)
    R = int(R)
    D = int(D)

    Dstride = 1
    for d in range(D + 1, nd):
        Dstride *= int(shape[d])

    ntot = 1
    for d in range(0, D):
        ntot *= int(shape[d])
    for d in range(D + 1, nd):
        ntot *= int(shape[d])
    if ntot < 1:
        ntot = 1

    nelem = 1
    for d in range(D + 1, nd):
        nelem *= int(shape[d])

    out = torch.empty(tuple(shape[:D] + [R * int(shape[D])] + shape[D + 1:]),
                      dtype=x.dtype, device=x.device)

    _ri_sort_kernel[(ntot, nelem)](x, out, Dstride, R, num_warps=1)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        R = int(self.repeat_interleave_repeats)
        D = int(self.sort_dim)
        return _launch(x, R, D)
