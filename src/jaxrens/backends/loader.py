"""Unified backend loader.

``load_backend(backend_type, **kwargs) -> EnergyBackend``

Single entry point for all energy backends.
"""

from __future__ import annotations

from typing import Any

from jaxrens.backends.base import EnergyBackend


def load_backend(
    backend_type: str,
    **kwargs: Any,
) -> EnergyBackend:
    """Load any energy backend through a single interface.

    Args:
        backend_type: One of "harmonic", "double_well", "gaussian_mixture",
            "lj", "neuralil", "mace", "jaxmd", "sgpr".
        **kwargs: Backend-specific keyword arguments.

    Returns:
        An EnergyBackend instance.

    Raises:
        ValueError: If backend_type is unknown.
    """
    match backend_type:
        case "harmonic":
            from jaxrens.backends.toy import create_harmonic

            return create_harmonic(**kwargs)
        case "double_well":
            from jaxrens.backends.toy import create_double_well

            return create_double_well(**kwargs)
        case "gaussian_mixture":
            from jaxrens.backends.toy import create_gaussian_mixture

            return create_gaussian_mixture(**kwargs)
        case "lj":
            from jaxrens.backends.lj import create_lj

            return create_lj(**kwargs)
        case "neuralil":
            from jaxrens.backends.neuralil import create_neuralil

            return create_neuralil(**kwargs)
        case "mace":
            from jaxrens.backends.mace import create_mace

            return create_mace(**kwargs)
        case "jaxmd":
            from jaxrens.backends.jaxmd import create_jaxmd

            return create_jaxmd(**kwargs)
        case "sgpr":
            try:
                from jax_sgpr.jaxrens_backend import create_sgpr
            except ImportError as exc:
                raise ImportError(
                    "The sgpr backend needs the jax_sgpr package "
                    "(agox/experiments/jax_sgpr): pip install -e <path>"
                ) from exc

            return create_sgpr(**kwargs)
        case _:
            raise ValueError(
                f"Unknown backend: {backend_type!r}. "
                f"Available: harmonic, double_well, gaussian_mixture, lj, neuralil, mace, jaxmd, sgpr"
            )
