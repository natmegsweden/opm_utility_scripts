"""Analog channel mapping and renaming utilities."""

__all__ = ['generate_analog_channel_mapping', 'rename_channels']


def __getattr__(name):
    from importlib import import_module

    modules = {'generate_analog_channel_mapping': '.mapping', 'rename_channels': '.rename'}
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
