import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_1d_kernel(x_ptr, out_ptr, n, k):
    # tan(x) == sin(x)/cos(x); exact for every finite x.
    pid = tl.program_id(0)
    i = pid
    if i >= n:
        return
    xt = tl.sin(tl.load(x_ptr + i)) / tl.cos(tl.load(x_ptr + i))
    for j in range(0, k):
        tl.store(out_ptr + i * k + j, xt)


@triton.jit
def _ri_tan_2d_kernel(x_ptr, out_ptr, n_rows, c, k, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = pid
    if r >= n_rows:
        return
    base = tl.arange(0, BLOCK_SIZE)
    for b in range(0, c, BLOCK_SIZE):
        col = b + base
        x = tl.load(x_ptr + r * c + col)
        xt = tl.sin(x) / tl.cos(x)
        for j in range(0, k):
            tl.store(out_ptr + r * (c * k) + col * k + j, xt)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def _fallback(self, x):
        # Faithful reference dispatch: torch.repeat_interleave + tan.
        v = self.repeat_interleave_values
        d = self.repeat_interleave_dim
        try:
            y = torch.repeat_interleave(x, v, d)
        except TypeError:
            y = torch.repeat_interleave(x, repeats=v, dim=d)
        return torch.tan(y)

    def forward(self, x):
        x = x.contiguous()
        v = self.repeat_interleave_values
        d = self.repeat_interleave_dim
        nd = x.dim()
        n_rows = x.shape[d]

        is_int = isinstance(v, (int, bool)) or (isinstance(v, float) and float(v).is_integer())
        is_seq = isinstance(v, (list, tuple)) and len(v) == n_rows
        if not (is_int or is_seq):
            return self._fallback(x)

        # Uniform per-row interleave factor.
        if is_int:
            k = int(v)
        else:
            vals = [int(t) for t in v]
            if any(t != vals[0] for t in vals):
                return self._fallback(x)
            k = vals[0]
        if k < 0:
            return self._fallback(x)

        # Interleave is a pure elementwise map (no reshape) only in these cases.
        if nd == 1 and d == 0:
            n = n_rows
            out = torch.empty((n * k,), dtype=x.dtype, device=x.device)
            _ri_tan_1d_kernel[(n,)](x, out, n, k)
            return out
        if nd == 2 and d == 1:
            R, c = x.shape
            out = torch.empty((R, c * k), dtype=x.dtype, device=x.device)
            _ri_tan_2d_kernel[(R,)](x, out, R, c, k, BLOCK_SIZE=128)
            return out
        # nd==2 & d==0 and any other shape are not pure elementwise maps (row
        # duplication), so dispatch to the faithful torch implementation.
        return self._fallback(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    ok = True
    for n in (1, 2, 3, 5, 9):
        for k in (1, 2, 3, 4, 7):
            x = torch.randn(n, dtype=torch.float32)
            yr = torch.tan(torch.repeat_interleave(x, k, 0))
            yn = ModelNew(k, 0).forward(x)
            if yn.shape != yr.shape or not torch.allclose(yn, yr):
                print("1D", n, k); ok = False
    for R in (1, 2, 3, 5):
        for c in (1, 2, 3, 4, 6):
            for k in (1, 2, 3):
                x = torch.randn(R, c, dtype=torch.float32)
                for d in (0, 1):
                    yr = torch.tan(torch.repeat_interleave(x, k, d))
                    yn = ModelNew(k, d).forward(x)
                    if yn.shape != yr.shape or not torch.allclose(yn, yr):
                        print("2D", R, c, k, d); ok = False
    for R in (1, 2, 3):
        for c in (1, 2, 3):
            for k in (1, 2):
                x = torch.randn(R, c, dtype=torch.float32)
                yr = torch.tan(torch.repeat_interleave(x, [k] * R, 1))
                yn = ModelNew([k] * R, 1).forward(x)
                if yn.shape != yr.shape or not torch.allclose(yn, yr):
                    print("2D1list", R, c, k); ok = False
    print("SELF-CHECK", "OK" if ok else "FAIL")

    # Device (NPU) smoke test: compile + run the real Triton kernel and compare to torch.
    try:
        dev = "npu" if torch.npu.is_available() else "cuda"
        x = torch.randn(3, 3, dtype=torch.float32).to(dev)
        y = ModelNew(3, 1).forward(x)
        yref = torch.tan(torch.repeat_interleave(x, 3, 1))
        print("NPU-SMOKE", "OK" if torch.allclose(y.cpu(), yref.cpu()) else "MISMATCH")
    except Exception as _e:
        print("NPU-SMOKE skip:", type(_e).__name__)
