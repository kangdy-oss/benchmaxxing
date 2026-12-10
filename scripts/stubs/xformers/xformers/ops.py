"""Stubs for the names open_lm references via `xformers.ops` (attention.py, model.py)."""


def _fail(name):
    raise RuntimeError(f"xformers stub called: {name}")


def memory_efficient_attention(*args, **kwargs):
    _fail("memory_efficient_attention")


class LowerTriangularMask:
    def __init__(self, *args, **kwargs):
        _fail("LowerTriangularMask")


class SwiGLU:
    def __init__(self, *args, **kwargs):
        _fail("SwiGLU")
