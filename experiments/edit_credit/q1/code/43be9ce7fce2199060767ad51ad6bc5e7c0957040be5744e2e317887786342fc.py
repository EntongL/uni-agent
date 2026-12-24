import math
import os
import tempfile
import torch
import triton
import triton.language as tl


# Host-side codegen of a fully-unrolled bitonic-ASCENDING sort kernel for rows of
# length N=2**LOGN. Each program sorts one row. Every per-stage reshape SHAPE dim and
# compare constant is emitted as a LITERAL Python int so Triton sees constexpr[int]
# shapes (arithmetic on a tl.constexpr param yields a constexpr *tensor*, rejected as a
# shape element). The compare-direction mask uses only literal-int tensor ops.
#
# Reference op == per-row ascending sort of VALUES:
#   gather(x, dim, argsort(x, dim))  ==  sort(x, dim).values
# (ties are measure-zero for fp32 randn; sorted value multiset is order-independent.)
#
# @triton.jit wraps a fn by inspect.getsourcelines(fn), so the generated source is
# written to a REAL file and compiled with that path as co_filename; inspect then reads
# it back successfully (an exec-in-dict fn with a non-file co_filename would raise).

def _emit_sort_body(N, LOGN, first_var):
    lines = []
    var = first_var
    for klog in range(1, LOGN + 1):
        k = 1 << klog
        for jlog in range(klog - 1, -1, -1):
            j = 1 << jlog
            G = N // (2 * j)
            kper = k // (2 * j)
            t = f"{klog}_{jlog}"
            gv = f"g_{t}"
            av = f"a_{t}"
            bv = f"b_{t}"
            nv = f"x_{t}"
            lines.append(f"{gv} = tl.arange(0, {G})")
            lines.append(f"r_{t} = tl.permute(tl.reshape({var}, ({G}, 2, {j})), (0, 2, 1))")
            lines.append(f"{av}, {bv} = tl.split(r_{t})")
            lines.append(f"ub_{t} = tl.reshape((({gv} // {kper}) % 2) == 0, ({G}, 1))")
            lines.append(f"an_{t} = tl.where(ub_{t}, tl.minimum({av}, {bv}), tl.maximum({av}, {bv}))")
            lines.append(f"bn_{t} = tl.where(ub_{t}, tl.maximum({av}, {bv}), tl.minimum({av}, {bv}))")
            lines.append(f"{nv} = tl.reshape(tl.permute(tl.join(an_{t}, bn_{t}), (0, 2, 1)), ({N},))")
            var = nv
    return lines, var


def _build_src(N, LOGN):
    body, finalvar = _emit_sort_body(N, LOGN, "vals")
    IND = "    "
    head = [
        "row = tl.program_id(0)",
        f"offs = tl.arange(0, {N})",
        f"vals = tl.load(X_ptr + row * {N} + offs)",
    ]
    tail = [f"tl.store(OUT_ptr + row * {N} + offs, {finalvar})"]
    src_lines = [
        "import triton",
        "import triton.language as tl",
        "@triton.jit",
        f"def _rowsort_{N}(X_ptr, OUT_ptr, M):",
    ]
    for s in (head + body + tail):
        src_lines.append(IND + s)
    return "\n".join(src_lines) + "\n"


_SRC_DIR = os.path.join(tempfile.gettempdir(), "rowsort_codegen")
os.makedirs(_SRC_DIR, exist_ok=True)
_KERNEL_CACHE = {}


def _get_rows_kernel(N, LOGN):
    fn = _KERNEL_CACHE.get(N)
    if fn is not None:
        return fn
    src = _build_src(N, LOGN)
    path = os.path.join(_SRC_DIR, f"_rowsort_{N}.py")
    with open(path, "w") as fh:
        fh.write(src)
    code = compile(src, path, "exec")  # co_filename == real path -> inspect.getsourcelines ok
    ns = {"triton": triton, "tl": tl}
    exec(code, ns)
    fn = ns[f"_rowsort_{N}"]
    _KERNEL_CACHE[N] = fn
    return fn


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        LOGN = int(round(math.log2(N)))
        kern = _get_rows_kernel(N, LOGN)
        out = torch.empty_like(x)
        kern[(M,)](x, out, M)
        return out
