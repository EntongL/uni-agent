import torch
import triton
import triton.language as tl


@triton.jit
def _sorted_add_kernel(x_ptr, addend_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    vals = tl.where(mask, vals, float('-inf'))
    svals = tl.sort(vals)
    addend = tl.load(addend_ptr)
    tl.store(out_ptr + offs, svals + addend, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = int(vector_size)
        self.addend = torch.nn.Parameter(torch.tensor(float(addend), dtype=torch.float32))

    def forward(self, x):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        ad = self.addend.data.reshape(()).float()
        n = int(xc.numel())
        _sorted_add_kernel[(1,)](xc, ad, out, n, BLOCK_SIZE=256)
        return out


if __name__ == "__main__":
    try:
        import torch as _t
        v = 10
        x = _t.randn(v)
        ref = None
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("refmod", "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level2_sort_gather_add-675d0f12566d460aa5582e663429fb53/reference.py")
            refmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(refmod)
            rm = refmod.Model(v, 5.0)
            ref = rm(x)
        except Exception as e:
            print("ref err", e)
        m = ModelNew(v, 5.0)
        got = m(x)
        print("got ", got.tolist())
        if ref is not None:
            print("ref ", ref.tolist())
            print("close ", bool(torch.allclose(got, ref)))
    except Exception as e:
        print("SMOKE-FAIL", repr(e))
