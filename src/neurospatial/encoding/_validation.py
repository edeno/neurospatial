"""Shared input validation helpers for encoding compute functions.

The public ``compute_*_rate(s)`` entry points and cell predicates share:

- ``_validate_times`` — finite, strictly increasing timestamps with at least
  two samples.
- ``validate_trajectory`` — joint length and dimensionality checks on
  ``(times, positions?, headings?)``, plus a warning for headings that look
  like degrees.

The smoothing-method validator lives in
``neurospatial.encoding._smoothing._validate_smoothing_parameters`` and
is intentionally not duplicated here; entry points should import it
directly.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from neurospatial._exceptions import InputError, _format_error
from neurospatial._validation import (
    format_times_positions_error,
    refuse_infinite,
    times_positions_problems,
    warn_if_angles_look_like_degrees,
)
from neurospatial.environment import Environment
from neurospatial.geometry import require_cartesian, wrong_position_columns

__all__ = [
    "_validate_env_argument",
    "_validate_times",
    "require_planar",
    "validate_trajectory",
]


def _validate_env_argument(env: object, *, context: str, arguments: str) -> None:
    """Raise ``TypeError`` if ``env`` is not an environment.

    Public ``compute_*_rate(s)`` and ``decode_position`` entry points use
    this to fail at the API boundary rather than letting a non-environment
    surface as a confusing ``AttributeError`` from a deep helper. The
    ``context`` label is the user-facing free-function name (e.g.
    ``"compute_spatial_rate"``) and is forwarded to the free-function
    error message.

    Parameters
    ----------
    env : object
        Object expected to be an ``Environment``.
    context : str
        Name of the calling public free function, used in the message.
    arguments : str
        Required argument names after ``env`` in the corrected public call.

    Raises
    ------
    TypeError
        If ``env`` is not an environment. The message shows how to build and
        pass one.
    """
    if not isinstance(env, Environment):
        description = type(env).__name__
        shape = getattr(env, "shape", None)
        if shape is not None:
            description += f" with shape {shape}"
        raise TypeError(
            _format_error(
                f"{context}() expects an Environment as its first argument, got {description}.",
                why="Why: spatial analysis needs the environment's geometry and bins.",
                fix="build one in the units of your positions, e.g. env = "
                'Environment.from_samples(positions, bin_size=2.0, units="cm"), '
                f"then call {context}(env, {arguments}).",
            )
        )


def require_planar(
    env: Environment, operation: str, *, why: str, fix: str, plane_why: str
) -> None:
    """Refuse a polar, 1-D or 3-D environment for a map built in the (x, y) plane.

    Parameters
    ----------
    env : Environment
        The environment passed with the positions.
    operation : str
        The refused call, e.g. ``"compute_view_rate()"``.
    why : str
        Why the operation needs Cartesian coordinates, for the polar refusal.
    fix : str
        How to fix the polar refusal.
    plane_why : str
        Why the operation needs the plane, for the 1-D or 3-D refusal.

    Raises
    ------
    CartesianOnlyError
        If ``env`` is polar.
    ValueError
        If ``env`` is not two-dimensional.
    """
    require_cartesian(env.coordinate_system, operation, why=why, fix=fix)
    if env.n_dims != 2:
        raise ValueError(
            _format_error(
                f"{operation} needs a 2-D environment; got a {env.n_dims}-D one.",
                why=f"Why: {plane_why}",
                fix="build the environment from the animal's 2-D (x, y) positions",
            )
        )


def _raise_input_problems(context: str, problems: list[tuple[str, str]]) -> None:
    """Report all input problems with their combined concrete fixes."""
    if not problems:
        return
    details = (
        problems[0][0]
        if len(problems) == 1
        else "invalid inputs:\n" + "\n".join(f"- {what}" for what, _ in problems)
    )
    raise InputError(
        _format_error(
            f"{context}: {details}",
            why="Why: timestamps in seconds and sample-aligned coordinates are needed to assign observations to the correct bins.",
            fix="; ".join(dict.fromkeys(fix for _, fix in problems)),
        )
    )


def _validate_times(times: NDArray[np.float64], *, context: str) -> None:
    """Check finite, strictly increasing timestamps with at least two samples.

    The same check, and the same messages, as :func:`validate_trajectory`
    without positions or headings.

    Parameters
    ----------
    times : ndarray, shape (n_samples,)
        Timestamps in seconds; a repeated timestamp is refused.
    context : str
        Name of the calling function, used in the error message.

    Raises
    ------
    ValueError
        If the shape, sample count, finite values or ordering is invalid.
    """
    validate_trajectory(times, context=context)


def validate_trajectory(
    times: NDArray[np.float64],
    positions: NDArray[np.float64] | None = None,
    headings: NDArray[np.float64] | None = None,
    *,
    context: str,
    n_dims: int | None = None,
    heading_unit: Literal["rad", "deg"] | None = None,
) -> None:
    """Check trajectory shapes, aligned sample rows and timestamp validity.

    All detected problems are reported together. NaN positions and headings
    remain valid missing observations for the binning layer to drop; an
    infinite one is refused (:func:`~neurospatial._validation.refuse_infinite`).
    Headings read as radians that look like degrees warn
    (:func:`warn_if_angles_look_like_degrees`).

    Parameters
    ----------
    times : ndarray, shape (n_samples,)
        Finite, strictly increasing timestamps in seconds, with at least two
        samples.
    positions : ndarray, shape (n_samples,) or (n_samples, n_dims), optional
        Coordinates aligned with times. One-dimensional positions are accepted
        for a one-dimensional environment.
    headings : ndarray, shape (n_samples,), optional
        Head directions aligned with times.
    context : str
        Name of the calling function, used in the error message.
    n_dims : int, optional
        Expected coordinate dimension of the environment.
    heading_unit : {"rad", "deg"} or None, optional
        The caller's ``angle_unit``, or None when the caller only accepts
        radians. Headings are checked for degrees unless it is ``"deg"``.

    Raises
    ------
    ValueError
        If timestamp validity, shapes, coordinate dimensions or lengths
        disagree, or if positions or headings hold an infinite value.

    Warns
    -----
    UserWarning
        When headings read as radians look like degrees.
    """
    problems, looks_swapped = times_positions_problems(times, positions)
    # Without positions there is no argument to have swapped times with.
    looks_swapped = looks_swapped and positions is not None
    if times.ndim == 1 and len(times) < 2:
        problems.append(f"At least 2 samples required, got {len(times)}.")
    if (
        positions is not None
        and n_dims is not None
        and (
            (positions.ndim == 1 and n_dims > 1)
            or (positions.ndim == 2 and positions.shape[1] != n_dims)
        )
    ):
        problems.append(f"Got {wrong_position_columns(positions.shape, n_dims)}.")
    if headings is not None:
        if headings.ndim != 1:
            problems.append(f"headings must be 1D, got shape {headings.shape}.")
        if times.ndim >= 1 and headings.ndim >= 1 and len(headings) != len(times):
            problems.append(
                f"times length ({len(times)}) must match headings length ({len(headings)})."
            )
    if problems:
        raise InputError(
            format_times_positions_error(
                problems,
                looks_swapped,
                call=context,
                positions=positions is not None,
            )
        )
    for name, values in (("positions", positions), ("headings", headings)):
        if values is not None:
            refuse_infinite(values, name=name, call=context)
    if headings is not None and heading_unit != "deg":
        warn_if_angles_look_like_degrees(
            headings,
            name="headings",
            context=context,
            angle_unit_keyword=heading_unit is not None,
        )
