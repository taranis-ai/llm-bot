"""Errors shared by clients and tasks; kept free of optional dependencies such as niquests."""


class UpstreamLLMError(RuntimeError):
    pass
