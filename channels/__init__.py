"""Channel selection, analog metadata and trigger utilities."""

__all__ = ['find_zero_location_channels', 'get_hpi_output_channels', 'pick_low_noise_meg_chs']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module('.core', __name__), name)
    globals()[name] = value
    return value
