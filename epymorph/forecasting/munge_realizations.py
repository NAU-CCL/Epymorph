"""
This module extends the functionality of munge over an additional axis, realizations.
"""

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Mapping, OrderedDict, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from typing_extensions import override

from epymorph import util
from epymorph.attribute import NamePattern

if TYPE_CHECKING:
    from epymorph.forecasting.pipeline import UnknownParam

AggregationMethod = str | Callable[[pd.Series], np.floating]


def _quantile_method(q_val: float) -> Callable[[pd.Series], np.floating]:
    """Returns a function that evaluates the given quantile."""

    def method(x: pd.Series) -> np.floating:
        return x.quantile(q_val)

    method.__name__ = f"quantile_{round(100 * q_val, 1):.1f}"
    return method


_every_025 = np.linspace(0.0, 1.0, 41)

agg_methods: dict[str, list[AggregationMethod]] = {
    "mean": ["mean"],
    "std": ["std"],
    "median": ["median"],
    "quantiles": [_quantile_method(q_val) for q_val in _every_025],
    # Supported quantiles are every 2.5%
    **{
        f"quantile_{round(100 * q_val, 1):.1f}": [_quantile_method(q_val)]
        for q_val in _every_025
    },
}
"""Dictionaries of aggregation methods."""


def quantiles_from_intervals(intervals: Sequence[float]) -> list[tuple[str, str]]:
    """
    Translate credible intervals to their corresponding endpoint quantile names.

    Note: for consistency of results, the intervals are sorted in descending order.
    An interval of zero is treated as the median, with both endpoints being the 50%
    quantile. Thus, don't depend on the list of endpoints being unique.

    Parameters
    ----------
    intervals :
        A list of credible intervals to compute. Each interval must be between 0 and
        100 in increments of 5.

    Returns
    -------
    :
        A list of quantile names, as tuples of (lower, upper).

    Raises
    ------
    ValueError
        If any interval width is outside the supported range or increment.
    """
    if any(not np.isfinite(v) or v < 0 or v > 100 or v % 5 != 0 for v in intervals):
        msg = "Credible intervals must be between 0 and 100 in increments of 5."
        raise ValueError(msg)

    def endpoints(v: float) -> tuple[float, float]:
        exterior = round((100.0 - v) / 2, 1)
        lower = 0.0 + exterior
        upper = 100.0 - exterior
        return lower, upper

    quantile_endpoints = (endpoints(v) for v in sorted(intervals, reverse=True))
    return [
        (f"quantile_{lower:.1f}", f"quantile_{upper:.1f}")
        for lower, upper in quantile_endpoints
    ]


@dataclass(frozen=True)
class ParameterStrategy:
    """
    A strategy for dealing with estimated parameters from the output of a filtering run.
    Strategies can include selection of a subset only.

    Typically you will create one of these by calling methods on a `ParameterSelector`
    instance.

    Parameters
    ----------
    parameters :
        A mapping of parameter names to unknown parameters.
    selection :
        A boolean mask for selection of a subset of unknown parameters.
    """

    parameters: Mapping[NamePattern, "UnknownParam"]
    """The available unknown parameters and their names."""
    selection: NDArray[np.bool_]
    """A boolean mask for selection of a subset of unknown parameters."""
    grouping: None
    """Grouping for parameters (not supported)."""
    aggregation: None
    """Aggregation for parameters (not supported)."""

    def disambiguate(self) -> OrderedDict[str, str]:
        """
        Create a name mapping to disambiguate estimated parameters that have
        the same name. This could happen in multistrata IPMs where the same
        parameter is estimated in multiple strata. The returned mapping includes
        only the selected parameters, but definition order is maintained.
        Keys are the unique name and values are the original names
        (because the original names might contain duplicates);
        so you will have to map into unique names by position, but can map
        back using this mapping directly.

        This function is intended for epymorph's internal use.
        """
        selected = [
            (i, q) for i, q in enumerate(self.parameters.keys()) if self.selection[i]
        ]
        qs_original = [str(q) for i, q in selected]
        qs_renamed = [f"{str(q)}_{i}" for i, q in selected]
        return OrderedDict(zip(qs_renamed, qs_original))

    @property
    def selected(self) -> Sequence["UnknownParam"]:
        """The parameters from the model which are selected, prior to any grouping."""
        return [q for sel, q in zip(self.selection, self.parameters.values()) if sel]

    @property
    @abstractmethod
    def labels(self) -> Sequence[str]:
        """Labels for the parameters in the result, after any grouping."""

    def disambiguate_groups(self) -> OrderedDict[str, str]:
        """
        Like method `disambiguate` but for working with quantities
        after any grouping has been performed. Since grouping estimated parameters
        is not yet supported, this is equivalent to `disambiguate`.
        This is included for the sake of API compatibility with other strategies.

        This function is intended for epymorph's internal use.
        """
        return self.disambiguate()


@dataclass(frozen=True)
class ParameterSelection(ParameterStrategy):
    """
    A selection of estimated parameters.

    Parameters
    ----------
    parameters :
        A mapping of parameter names to unknown parameters.
    selection :
        A boolean mask for selection of a subset of unknown parameters.
    """

    parameters: Mapping[NamePattern, "UnknownParam"]
    """A dictionary of unknown parameters."""
    selection: NDArray[np.bool_]
    """A boolean mask for selection of a subset of parameters."""
    grouping: None = field(init=False, default=None)
    """Grouping for parameters (not supported)."""
    aggregation: None = field(init=False, default=None)
    """Aggregation for parameters (not supported)."""

    @property
    @override
    def labels(self) -> Sequence[str]:
        return [
            str(k)
            for sel, (k, _) in zip(self.selection, self.parameters.items())
            if sel
        ]


class ParameterSelector:
    """
    A utility class for selecting a subset of the estimated parameters. Most of the time
    you obtain one of these using `FilterOutput`'s `select_parameter` property.

    Parameters
    ----------
    parameters :
        The available unknown parameters by name.
    """

    parameters: Mapping[NamePattern, "UnknownParam"]
    """A dictionary of unknown parameters."""

    def __init__(self, parameters: Mapping[NamePattern, "UnknownParam"]):
        self.parameters = parameters

    def _mask(
        self,
        parameters_boolean: bool | list[bool] = False,
    ) -> NDArray[np.bool_]:
        m = np.zeros(shape=len(self.parameters), dtype=np.bool_)
        if parameters_boolean is not False:
            m[:] = parameters_boolean

        return m

    def all(self) -> ParameterSelection:
        """
        Select all parameters.

        Returns
        -------
        :
            The selection object.
        """
        m = self._mask(parameters_boolean=True)
        return ParameterSelection(self.parameters, m)

    def by_name(self, *patterns: str | NamePattern) -> ParameterSelection:
        """
        Select parameters by name.

        Parameters
        ----------
        patterns :
            A list of parameter name patterns to match, as a var-arg.

        Returns
        -------
        :
            The selection object.

        Raises
        ------
        ValueError
            If any pattern does not match an available parameter.
        """
        if len(patterns) == 0:
            mask = self._mask(parameters_boolean=True)
        else:
            mask = self._mask()
            for p in patterns:
                p = NamePattern.of(p)
                curr = self._mask(
                    parameters_boolean=[
                        (p.match(name)) for name in self.parameters.keys()
                    ]
                )
                if not np.any(curr):
                    err = f"Pattern '{str(p)}' did not match any parameters."
                    raise ValueError(err)
                mask |= curr

        return ParameterSelection(self.parameters, mask)


@dataclass(frozen=True)
class RealizationStrategy:
    """
    A strategy for dealing with the realization axis, e.g., in processing results.
    Strategies can include random sampling and aggregation.

    Typically you will create one of these by calling methods on a `RealizationSelector`
    instance.

    Parameters
    ----------
    num_realizations:
        The number of realizations.
    selection:
        An array of integers for which realization indices are selected.
    aggregation:
        A list of methods for aggregating the realization data.
    """

    num_realizations: int
    """The number of realizations in the original output."""
    selection: NDArray[np.intp]
    """An array of integers for which realization indices are selected."""
    aggregation: list[AggregationMethod] | None
    """A method (or methods) for aggregating the realization data."""


@dataclass(frozen=True)
class RealizationAggregation(RealizationStrategy):
    """
    A kind of `RealizationStrategy` describing an aggregate operation on realizations.

    Typically you will create one of these by calling methods on a `RealizationSelector`
    instance.

    Parameters
    ----------
    num_realizations :
        The number of realizations.
    selection :
        An array of integers for which realization indices are selected.
    aggregation :
        A method (or methods) for aggregating the realization data.
    """

    num_realizations: int
    """The number of realizations in the original output."""
    selection: NDArray[np.intp]
    """An array of integers for which realization indices are selected."""
    aggregation: list[AggregationMethod]
    """A method (or methods) for aggregating the realization data."""


@dataclass(frozen=True)
class RealizationSelection(RealizationStrategy):
    """
    A kind of `RealizationStrategy` describing a sub-selection of realizations.
    A selection performs no grouping or aggregation.

    Parameters
    ----------
    num_realizations :
        The number of realizations.
    selection :
        An array of integers for which realization indices are selected.
    aggregation :
        A method (or methods) for aggregating the realization data.
    """

    num_realizations: int
    """The number of realizations in the original output."""
    selection: NDArray[np.intp]
    """An array of integers for which realization indices are selected."""
    aggregation: None = field(init=False, default=None)
    """A method (or methods) for aggregating the realization data."""

    def agg(self, aggs: list[str]) -> RealizationAggregation:
        """
        Aggregate the selected realizations using the specified aggregation methods.

        Parameters
        ----------
        aggs :
            A list of aggregation method names. In general, one data series
            will be produced for each aggregation method. Supported methods
            are: "mean", "std", "median", "quantiles" (for a default set of
            quantiles), and a specified quantile in the format
            "quantile_<value>" where values are range from 0.0 to 100.0 with a
            step of 2.5%, like "quantile_0.0", "quantile_2.5", etc.

        Returns
        -------
        :
            The aggregation strategy object.
        """
        if len(aggs) == 0:
            raise ValueError("No realization aggregation method supplied.")
        if any((agg := name) not in agg_methods for name in aggs):
            raise ValueError(f"{agg} is not a supported aggregator. ")
        agg_list = [m for name in aggs for m in agg_methods[name]]
        return RealizationAggregation(self.num_realizations, self.selection, agg_list)

    def mean(self) -> RealizationAggregation:
        """
        Aggregate the selected realizations using the mean. Equivalent to
        `agg(["mean"])`.

        Returns
        -------
        :
            The aggregation strategy object.
        """
        return self.agg(["mean"])

    def std(self) -> RealizationAggregation:
        """
        Aggregate the selected realizations using the standard deviation. Equivalent to
        `agg(["std"])`.

        Returns
        -------
        :
            The aggregation strategy object.
        """
        return self.agg(["std"])

    def quantiles(self) -> RealizationAggregation:
        """
        Aggregate the selected realizations using a standard set of quantiles.
        Equivalent to `agg(["quantiles"])`.

        Returns
        -------
        :
            The aggregation strategy object.
        """
        return self.agg(["quantiles"])

    def intervals(
        self,
        intervals: Sequence[float],
        *,
        include_median: bool = True,
    ) -> RealizationAggregation:
        """
        Aggregate the selected realizations using a set of credible intervals.

        Parameters
        ----------
        intervals :
            A list of credible intervals to compute. Each interval must be between 0
            and 100 in increments of 5.
        include_median :
            Whether to include the median in the aggregation. Default is True.

        Returns
        -------
        :
            The aggregation strategy object.
        """
        quantiles = list(chain.from_iterable(quantiles_from_intervals(intervals)))
        if include_median:
            quantiles.append("quantile_50.0")
        return self.agg(util.filter_unique(quantiles))


class RealizationSelector:
    """
    A utility class for selecting a subset of the realizations. Most of the time you
    obtain one of these using `FilterOutput`'s `select_realization` property.

    Parameters
    ----------
    num_realizations :
        The number of realizations available for selection.
    """

    _num_realizations: int
    """The number of realizations in the original output."""

    def __init__(self, num_realizations: int):
        self._num_realizations = num_realizations

    def all(self) -> RealizationSelection:
        """
        Select all realizations.

        Returns
        -------
        :
            The selection object.
        """
        return RealizationSelection(
            self._num_realizations,
            np.arange(self._num_realizations),
        )

    def sample(
        self,
        *,
        rng: np.random.Generator,
        size: int | np.integer,
    ) -> RealizationSelection:
        """
        Select a random subset of the realizations.

        Parameters
        ----------
        rng :
            The numpy random generator to sample from.
        size :
            The number of samples to draw.

        Returns
        -------
        :
            The selection object.

        Raises
        ------
        ValueError
            If `size` is outside the supported range.
        """
        if (size <= 0) or (size > self._num_realizations):
            raise ValueError(
                (
                    "Sample size must be greater than zero "
                    "and at most the number of realizations."
                )
            )

        if not isinstance(rng, np.random.Generator):
            raise ValueError("Parameter rng must be a NumPy random number generator.")

        indices = rng.choice(self._num_realizations, size, replace=False)

        return RealizationSelection(self._num_realizations, indices)
