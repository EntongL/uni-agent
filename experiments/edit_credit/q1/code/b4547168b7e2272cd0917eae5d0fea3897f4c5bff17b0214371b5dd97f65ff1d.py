import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    t = tl.math.tanh(x)
    tmax = tl.max(t, axis=0)
    e = tl.exp(t - tmax)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xt = x  # tensor on npu
        t_ref = torch.tanh(xt)
        smax = t_ref.max(dim=1, keepdim=True).values
        e_ref = torch.exp(t_ref - smax)
        denom_ref = e_ref.sum(dim=1, keepdim=True)
        y_ref = e_ref / denom_ref
        M, N = xt.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        y_tri = torch.empty((M, N), dtype=torch.float32, device=xt.device)
        _probe_kernel[(M,)](xt, y_tri, N, BLOCK_SIZE=BLOCK_SIZE)

        info = {}
        try:
            info["x_dtype"] = str(xt.dtype)
            info["y_ref_dtype"] = str(y_ref.dtype)
            info["y_tri_dtype"] = str(y_tri.dtype)
            info["x_row0"] = [round(float(v), 6) for v in xt[0].tolist()]
            info["t_row0"] = [round(float(v), 6) for v in t_ref[0].tolist()]
            info["e_row0"] = [round(float(v), 6) for v in e_ref[0].tolist()]
            info["y_ref_row0"] = [round(float(v), 8) for v in y_ref[0].tolist()]
            info["y_tri_row0"] = [round(float(v), 8) for v in y_tri[0].tolist()]
            e_ns = torch.exp(t_ref)
            y_ns = e_ns / e_ns.sum(dim=1, keepdim=True)
            info["y_ns_row0"] = [round(float(v), 8) for v in y_ns[0].tolist()]
        except Exception as ex:  # noqa
            info["err"] = repr(ex)
        try:
            with open("/tmp/kdbg.json", "w") as f:
                f.write(str(info))
        except Exception:
            pass
        return y_tri
