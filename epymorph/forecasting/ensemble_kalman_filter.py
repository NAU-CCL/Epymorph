"""
Simulator and utility classes for running an ensemble Kalman filter for state and
parameter estimation.
"""

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from numpy.typing import NDArray
from typing_extensions import override

from epymorph.attribute import NamePattern
from epymorph.forecasting.filter import (
    FilterOutput,
    FilterSimulator,
    _FilterHistory,
    _FilterUpdateResult,
)


def _kalman_gain(
    values: NDArray, simulated_dev: NDArray, residual_cov_inverse: NDArray
) -> NDArray:
    """
    Compute the gain for values with realizations on the first axis.

    Simulated observation deviations have axes realization and observed quantity.
    The gain has the remaining value axes followed by the observed quantity axis.
    """
    values_dev = values - values.mean(axis=0, keepdims=True)
    cov_const = 1 / (values.shape[0] - 1)
    cross_cov = cov_const * (np.moveaxis(values_dev, 0, -1) @ simulated_dev)
    return cross_cov @ residual_cov_inverse


@dataclass(frozen=True)
class _EnsembleKalmanFilterContext:
    """
    Stores additional context and diagnostic information for the ensemble Kalman filter
    update.
    """


@dataclass(frozen=True)
class EnsembleKalmanFilterOutput(FilterOutput):
    """
    Output object for the ensemble Kalman filter.

    Parameters
    ----------
    simulator :
        The simulator used to produce the output.
    initial_params :
        Smoothed initial values for each unknown parameter, by realization and node.
    """

    simulator: "EnsembleKalmanFilterSimulator"
    """The simulator used to produce the output."""

    initial_params: Mapping[NamePattern, NDArray[np.float64]] = field(
        default_factory=dict, kw_only=True
    )
    """Smoothed initial values for each unknown parameter, by realization and node."""


@dataclass(frozen=True)
class EnsembleKalmanFilterSimulator(FilterSimulator[_EnsembleKalmanFilterContext]):
    """
    A simulator for running an ensemble Kalman filter to estimate the state and
    parameters of a system.

    The ensemble Kalman filter, relative to the particle filter, is better for high
    dimensional systems and systems with model error, i.e. where the model differs
    significantly from the data-generating process. The ensemble Kalman filter uses a
    weak Gaussian approximation during the update step, meaning that, unlike the
    particle filter, the resulting trajectories only approximate true trajectories of
    the system.

    Parameters
    ----------
    config : PipelineConfig
        The RUME, number of realization, initial (prior) compartment values, and unknown
        parameters to estimate.
    observations : Observations
        The observations used to estimate the compartment and parameter values.
    movement_data_mode :
        Report compartment and event time series by visit node (the default) or home
        node. Final compartments always use home nodes.
    smooth :
        Update the full ensemble history with each observation. Defaults to True.
        Set to False to apply each observation only to the current ensemble.
    """

    smooth: bool = field(default=True, kw_only=True)

    @override
    def _initialize_filter_context(self):
        return _EnsembleKalmanFilterContext()

    @override
    def _update(
        self,
        current_observation: NDArray,
        current_predictions: NDArray,
        prior_compartments: NDArray,
        prior_params: Mapping[NamePattern, NDArray],
        filter_context: _EnsembleKalmanFilterContext | None,
        rng: np.random.Generator,
        *,
        history: _FilterHistory,
    ) -> _FilterUpdateResult[_EnsembleKalmanFilterContext]:
        """
        Run the update step of the ensemble Kalman filter (EnKF) for each node
        independently. The EnKF update can produce negative values so the
        compartments values are clipped to be positive after the update step.
        The Kalman gain matrix is decomposed into separate blocks in order to update the
        compartments, parameters, and predicted values separately. In particular this
        decomposition assumes the parameters are conditionally independent (conditioned
        on the compartment values) from the observed values.

        With smoothing enabled, the initial ensemble and each recorded compartment,
        event, and parameter slice are updated using their own gains and the current
        observation residuals.
        """
        posterior_value = current_predictions.copy().astype(np.float64)

        current_compartments = prior_compartments.copy()
        current_params = {k: prior_params[k].copy() for k in prior_params.keys()}
        initial = history.initial.copy()
        initial_params = {
            name: values.copy() for name, values in history.initial_params.items()
        }
        compartment_history = history.compartments.copy()
        event_history = history.events.copy()
        param_history = {
            name: values.copy() for name, values in history.estimated_params.items()
        }

        # Give the initial ensembles a one-slice time axis for the history updates.
        count_histories = (initial[:, np.newaxis], compartment_history, event_history)
        parameter_histories = [
            values[:, np.newaxis] for values in initial_params.values()
        ]
        parameter_histories.extend(param_history.values())

        # Hard code localization
        for i_node in range(self.rume.scope.nodes):
            observation_is_missing = (current_observation.size == 0) or np.ma.is_masked(
                current_observation["value"][i_node, ...]
            )

            if observation_is_missing:
                continue

            observation = current_observation["value"][i_node, ...]

            cov_const = 1 / (self.num_realizations - 1)
            simulated_observations = self.observations.likelihood.sample(
                current_predictions[:, i_node, ...], rng=rng
            )
            simulated_mean = simulated_observations.mean(axis=0, keepdims=True)
            simulated_dev = simulated_observations - simulated_mean
            residual_cov = cov_const * np.matmul(simulated_dev.T, simulated_dev)
            residual_cov_inverse = np.linalg.pinv(residual_cov)
            residuals = observation - simulated_observations

            kalman_gain_compartments = _kalman_gain(
                current_compartments[:, i_node, :], simulated_dev, residual_cov_inverse
            )
            compartments_correction = np.rint(
                residuals @ kalman_gain_compartments.T
            ).astype(np.int64)
            current_compartments[:, i_node, :] += compartments_correction

            for values in current_params.values():
                gain = _kalman_gain(
                    values[:, i_node], simulated_dev, residual_cov_inverse
                )
                values[:, i_node] += residuals @ gain

            kalman_gain_prediction = _kalman_gain(
                current_predictions[:, i_node, ...], simulated_dev, residual_cov_inverse
            )
            posterior_value[:, i_node, ...] += residuals @ kalman_gain_prediction.T

            if not self.smooth:
                continue

            for counts in count_histories:
                for step in range(counts.shape[1]):
                    values = counts[:, step, i_node, :]
                    gain = _kalman_gain(values, simulated_dev, residual_cov_inverse)
                    correction = np.rint(residuals @ gain.T).astype(values.dtype)
                    values += correction
                    np.maximum(values, 0, out=values)

            for estimates in parameter_histories:
                for day in range(estimates.shape[1]):
                    values = estimates[:, day, i_node]
                    gain = _kalman_gain(values, simulated_dev, residual_cov_inverse)
                    values += residuals @ gain

        current_compartments = np.clip(current_compartments, a_min=0, a_max=None)
        posterior_value = np.clip(posterior_value, a_min=0, a_max=None)
        return _FilterUpdateResult(
            current_compartments=current_compartments,
            current_params=current_params,
            posterior_values=posterior_value,
            filter_context=_EnsembleKalmanFilterContext(),
            history=_FilterHistory(
                initial=initial,
                initial_params=initial_params,
                compartments=compartment_history,
                events=event_history,
                estimated_params=param_history,
            ),
        )

    @override
    def run(self, rng):
        run_filter_result = self._run_filter(rng=rng)
        return EnsembleKalmanFilterOutput(
            simulator=self,
            final_compartments=run_filter_result.final_compartments,
            final_params=run_filter_result.final_params,
            compartments=run_filter_result.compartments,
            events=run_filter_result.events,
            initial=run_filter_result.initial,
            initial_params=run_filter_result.initial_params,
            estimated_params=run_filter_result.estimated_params,
            posterior_values=run_filter_result.posterior_values,
            movement_data_mode=self.movement_data_mode,
        )
