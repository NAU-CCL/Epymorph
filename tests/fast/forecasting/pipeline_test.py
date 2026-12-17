from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from epymorph.attribute import NamePattern
from epymorph.data.ipm.sirh import SIRH
from epymorph.data.mm.no import No
from epymorph.data_type import SimDType
from epymorph.forecasting.dynamic_params import Static
from epymorph.forecasting.ensemble_kalman_filter import EnsembleKalmanFilterSimulator
from epymorph.forecasting.filter import ModelLink, Observations
from epymorph.forecasting.likelihood import GaussianLikelihood
from epymorph.forecasting.pipeline import (
    PipelineConfig,
    UnknownParam,
    munge_pipeline_output,
)
from epymorph.geography.us_census import StateScope
from epymorph.initializer import Explicit
from epymorph.rume import SingleStrataRUME
from epymorph.simulator.basic.basic_simulator import BasicSimulator
from epymorph.time import EveryNDays, TimeFrame
from epymorph.tools.data import munge
from epymorph.util import to_date_value_array


@pytest.mark.parametrize("has_estimated_params", [False, True])
def test_pipeline_dataframe(filter_output, has_estimated_params):
    output = filter_output
    param_name = NamePattern.of("test_0")
    if has_estimated_params:
        output.estimated_params[param_name][0, 0, 0] = 0.25
    else:
        config = replace(output.simulator.config, unknown_params={})
        output = replace(
            output,
            simulator=replace(output.simulator, config=config),
            final_params={},
            estimated_params={},
        )

    actual = output.dataframe
    rume = output.rume

    # Check that the unique values in each index column match what is expected.
    expected_index_values = {
        "realization": np.arange(output.num_realizations),
        "tick": np.arange(rume.num_ticks),
        "date": rume.time_frame.to_numpy(),
        "node": rume.scope.node_ids,
    }
    for name, values in expected_index_values.items():
        pd.testing.assert_index_equal(
            pd.Index(actual[name].unique()),
            pd.Index(values),
            exact=False,
            check_order=False,
            obj=f"Unique {name} values",
        )

    pd.testing.assert_index_equal(
        actual.columns[:4], pd.Index(expected_index_values.keys())
    )

    # Check that each combination of index values is unique.
    row_keys = pd.MultiIndex.from_frame(actual[expected_index_values.keys()])
    pd.testing.assert_index_equal(row_keys, row_keys.unique())

    # Check the data columns.
    expected_data = {
        **{
            compartment.name.full: output.compartments[..., i].ravel().astype(SimDType)
            for i, compartment in enumerate(rume.ipm.compartments)
        },
        **{
            event.name.full: output.events[..., i].ravel().astype(SimDType)
            for i, event in enumerate(rume.ipm.events)
        },
    }
    if has_estimated_params:
        day_indices = np.arange(rume.time_frame.days).repeat(rume.num_tau_steps)
        expected_data[str(param_name)] = (
            output.estimated_params[param_name][:, day_indices, :]
            .ravel()
            .astype(np.float64)
        )

    pd.testing.assert_frame_equal(actual.iloc[:, 4:], pd.DataFrame(expected_data))


def test_basic_pipeline_munge(rume, filter_output):
    # Test with a selection in each axis
    # and for parameters as well as compartments and events
    realization = filter_output.select_realization.all()
    time = rume.time_frame.select.days(0, 1)
    geo = rume.scope.select.all()
    quantity = filter_output.select_parameter.by_name("test_0")

    # Test using munge on a parameter value
    actual = munge_pipeline_output(filter_output, realization, geo, time, quantity)
    expected = pd.DataFrame(
        {
            "realization": np.repeat(
                np.arange(0, realization.num_realizations, 1), geo.scope.nodes * 2
            ),
            "time": np.tile(
                np.repeat(np.array([0, 1]), geo.scope.nodes),
                realization.num_realizations,
            ),
            "geo": np.tile(geo.scope.node_ids, realization.num_realizations * 2),
            "*::*::test_0": np.ones(geo.scope.nodes * realization.num_realizations * 2),
        }
    )

    # Don't check the dtype due to platform differences. It is relatively
    # inconsequential whether realization indices are int32 or int64.
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)

    # Test using munge on a compartment value
    quantity = rume.ipm.select.compartments("S")
    actual = munge_pipeline_output(filter_output, realization, geo, time, quantity)

    expected = pd.DataFrame(
        {
            "realization": np.repeat(
                np.arange(0, realization.num_realizations, 1), geo.scope.nodes * 2
            ),
            "time": np.tile(
                np.repeat(np.array([0, 1]), geo.scope.nodes),
                realization.num_realizations,
            ),
            "geo": np.tile(geo.scope.node_ids, realization.num_realizations * 2),
            "S": np.ones(geo.scope.nodes * realization.num_realizations * 2),
        }
    )
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_aggregation_pipeline_munge(rume, filter_output):
    # Test specific aggregations across the realization axis

    # Test aggregation for the mean
    # This primarily makes sure the multi-index is there with the correct labels.
    realization = filter_output.select_realization.all().agg(["mean"])
    time = rume.time_frame.select.days(0, 1)
    geo = rume.scope.select.all()
    quantity = filter_output.select_parameter.by_name("test_0")

    actual = munge_pipeline_output(filter_output, realization, geo, time, quantity)

    data = {
        "time": np.repeat(np.array([0, 1], dtype=np.int64), geo.scope.nodes),
        "geo": np.tile(geo.scope.node_ids, 2),
        "value": np.ones(geo.scope.nodes * 2),
    }

    columns = pd.MultiIndex.from_tuples(
        [("time", ""), ("geo", ""), ("*::*::test_0", "mean")]
    )

    expected = pd.DataFrame(data.values(), index=columns).T
    expected = expected.astype(
        {("time", ""): "int64", ("*::*::test_0", "mean"): "float64"}
    )

    # Don't check the dtype due to platform differences. It is relatively
    # inconsequential whether time ticks are int32 or int64.
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)

    # Test aggregation for the std
    # This primarily makes sure the multi-index is there with the correct labels.
    realization = filter_output.select_realization.all().agg(["std"])
    data["value"] = np.zeros(geo.scope.nodes * 2)

    actual = munge_pipeline_output(filter_output, realization, geo, time, quantity)

    columns = pd.MultiIndex.from_tuples(
        [("time", ""), ("geo", ""), ("*::*::test_0", "std")]
    )

    expected = pd.DataFrame(data.values(), index=columns).T
    expected = expected.astype(
        {("time", ""): "int64", ("*::*::test_0", "std"): "float64"}
    )

    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


@pytest.mark.parametrize("time_grouping", ["tick", "day", "epiweek"])
@pytest.mark.parametrize("aggregate_geo", [False, True])
@pytest.mark.parametrize("aggregate_realizations", [False, True])
def test_pipeline_munge_preserves_temporal_order(
    temporal_order_output, time_grouping, aggregate_geo, aggregate_realizations
):
    output = temporal_order_output
    rume = output.rume
    geo = rume.scope.select.all()
    if aggregate_geo:
        geo = geo.sum()
    time = rume.time_frame.select.all()
    if time_grouping != "tick":
        time = time.group(time_grouping).agg()
    realization = output.select_realization.all()
    if aggregate_realizations:
        realization = realization.mean()

    actual = munge_pipeline_output(
        output, realization, geo, time, rume.ipm.select.compartments("S", "I")
    )
    expected_time = {
        "tick": [0, 1, 2, 3],
        "day": list(pd.date_range("2021-03-05", periods=4)),
        "epiweek": ["2021-9", "2021-10"],
    }[time_grouping]
    ticks = np.array([1, 3] if time_grouping == "epiweek" else [0, 1, 2, 3])
    geo_nodes = [("*", 10)] if aggregate_geo else [("04", 0), ("35", 10)]
    realizations = [1] if aggregate_realizations else range(3)

    for location, node_offset in geo_nodes:
        for realization_index in realizations:
            if aggregate_realizations:
                group = actual[actual[("geo", "")] == location]
                times = group[("time", "")]
                susceptible = group[("S", "mean")]
                infectious = group[("I", "mean")]
            else:
                group = actual[
                    (actual["geo"] == location)
                    & (actual["realization"] == realization_index)
                ]
                times = group["time"]
                susceptible = group["S"]
                infectious = group["I"]

            expected_values = 100 * realization_index + 3 * ticks
            if aggregate_geo:
                expected_values = 2 * expected_values + node_offset
            else:
                expected_values = expected_values + node_offset
            np.testing.assert_array_equal(times, expected_time)
            np.testing.assert_array_equal(susceptible, expected_values)
            np.testing.assert_array_equal(
                infectious, expected_values + (2 if aggregate_geo else 1)
            )


def test_ensemble_kalman_filter():
    rume = SingleStrataRUME.build(
        ipm=SIRH(),
        mm=No(),
        scope=StateScope.in_states(["AZ"], year=2020),
        init=Explicit(np.array([[4_500_000, 499_500, 2_000_000, 500]], dtype=np.int64)),
        time_frame=TimeFrame.of(start_date="2021-01-01", duration_days=7),
        params={
            "beta": 0.4,
            "gamma": 1 / 5,
            "xi": 0,
            "hospitalization_prob": 100 / 100_000,
            "hospitalization_duration": 5.0,
        },
    )

    out = BasicSimulator(rume=rume).run(rng_factory=lambda: np.random.default_rng(0))

    geo = rume.scope.select.all()
    time = rume.time_frame.select.all().group(EveryNDays(7)).agg("sum")
    quantity = rume.ipm.select.events("I->H")

    munge_df = munge(out, geo=geo, time=time, quantity=quantity)

    source = to_date_value_array(
        dates=munge_df.iloc[:, 0].to_numpy(),
        values=munge_df.iloc[:, 2].to_numpy().reshape(-1, 1),
    )

    observations = Observations(
        source=source,
        model_link=ModelLink(geo=geo, time=time, quantity=quantity),
        likelihood=GaussianLikelihood(50),
    )

    num_realizations = 9
    initial_beta = np.linspace(0.1, 0.5, num_realizations).reshape(-1, 1)

    filter_sim = EnsembleKalmanFilterSimulator(
        config=PipelineConfig.from_rume(
            rume,
            num_realizations=num_realizations,
            unknown_params={
                "beta": UnknownParam(prior=initial_beta.copy(), dynamics=Static())
            },
        ),
        observations=observations,
    )

    filter_out = filter_sim.run(rng=np.random.default_rng(0))

    prior_infected = filter_out.compartments[:, -1, :, 1]
    posterior_infected = filter_out.final_compartments[:, :, 1]

    # The true beta is in the upper range of the prior, so the posterior infection
    # should increase relative to the prior infection.
    np.testing.assert_array_less(prior_infected.mean(), posterior_infected.mean())

    # The uncertainty of the posterior should always be lower than the prior.
    np.testing.assert_array_less(posterior_infected.std(), prior_infected.std())

    prior_beta = filter_out.estimated_params[NamePattern.of("beta")][:, -1, :]
    posterior_beta = filter_out.final_params[NamePattern.of("beta")]

    # Beta is modeled as a static parameter, so the prior should be equal to the
    # initial value.
    np.testing.assert_array_equal(prior_beta, initial_beta)

    # The true beta is in the upper range of the prior, so the posterior should be
    # larger.
    np.testing.assert_array_less(prior_beta.mean(), posterior_beta.mean())

    # The uncertainty of the posterior should be lower than the prior.
    np.testing.assert_array_less(posterior_beta.std(), prior_beta.std())
