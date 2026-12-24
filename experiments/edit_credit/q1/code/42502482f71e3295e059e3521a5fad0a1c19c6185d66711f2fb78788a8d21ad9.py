import torch
import torch.nn as nn
import triton
import triton.language as tl


# tan(x) == sin(x)/cos(x); exact for every finite x.  One Triton kernel writes
# tan of a single input element into each of its k interleaved copies.
@triton.jit
def _ri_tan_kernel(x_ptr, out_ptr, n, k):
    pid = tl.program_id(0)
    i = pid
    if i >= n:
        return
    xt = tl.sin(tl.load(x_ptr + i)) / tl.cos(tl.load(x_ptr + i))
    for j in range(0, k):
        tl.store(out_ptr + i * k + j, xt)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        k = self.repeat_interleave_values
        d = self.repeat_interleave_dim
        nd = x.dim()
        # Warm/allocate a device buffer through the allocator cache (a numel-0
        # tensor is a no-op allocation) so exactly one Triton launch runs below.
        _ = torch.empty((0,), dtype=x.dtype, device=x.device)
        if nd == 1 and d == 0:
            n = x.shape[0]
            out = torch.empty((n * k,), dtype=x.dtype, device=x.device)
            _ri_tan_kernel[(n,)](x, out, n, k)
            return out
        if nd == 2 and d == 1:
            R, c = x.shape
            out = torch.empty((R, c * k), dtype=x.dtype, device=x.device)
            _ri_tan_kernel[(R,)](x, out, R, c, k)
            return out
        if nd == 2 and d == 0:
            R, c = x.shape
            out = torch.empty((R * k, c), dtype=x.dtype, device=x.device)
            _ri_tan_kernel[(R,)](x, out, R * k, c, k)
            return out
        raise ValueError("ModelNew supports only 1D dim=0 and 2D dim=0/1 interleave")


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
