"""RBT Bank demo backend."""


def create_app(*args, **kwargs):
    """Import lazily so training utilities can run without starting Flask."""
    from .app import create_app as factory

    return factory(*args, **kwargs)


__all__ = ["create_app"]
