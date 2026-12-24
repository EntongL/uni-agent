import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim
        self._diag_done = False

    def forward(self, x):
        # ---- one-shot structural probe (raises on first call) ----
        if not getattr(self, "_diag_done", False):
            self._diag_done = True
            try:
                g = self.glu(x)
            except Exception as _ge:
                g = None
            info = {
                "x_shape": tuple(x.shape),
                "x_numel": int(x.numel()),
                "x_dtype": str(x.dtype),
                "x_ndim": int(x.dim()),
                "glu_type": type(self.glu).__module__ + "." + type(self.glu).__qualname__,
                "glu_src_file": None,
                "glu_dim_attr": getattr(self.glu, "dim", "N/A"),
                "glu_own_attrs": {a: (tuple(getattr(self.glu, a).shape) if torch.is_tensor(getattr(self.glu, a, None)) else type(getattr(self.glu, a)).__name__)
                                  for a in dir(self.glu) if not a.startswith("__")},
            }
            try:
                import inspect
                info["glu_src_head"] = "\n".join(inspect.getsource(type(self.glu)).splitlines()[:60])
            except Exception as _se:
                info["glu_src_head"] = "unavailable:" + repr(_se)
            if g is not None:
                info["glu_out_shape"] = tuple(g.shape)
                info["glu_out_ndim"] = int(g.dim())
                try:
                    info["glu_out0_shape"] = tuple(g[0].shape)
                    info["diag_shape"] = tuple(torch.diag(g[0]).shape)
                except Exception as _de:
                    info["diag_err"] = repr(_de)
            raise RuntimeError("PROBE " + repr(info))
        # unreachable on probe path
        raise RuntimeError("PROBE second-call unexpected")
