import unittest
import numpy as np
from pyomo.environ import Objective, minimize

from doper import DOPER, get_solver
from doper.models.basemodel import base_model
from doper.models.battery import add_battery
from doper.resources.pwl.pwl import _is_pwl_power, _parse_pwl_table
import doper.examples as example
from doper.utility import default_output_list


# Example PWL table matching the Modelica reference model
EXAMPLE_PWL_TABLE = [
    [0.0, 5000, 0],
    [0.1, 5000, -2000],
    [0.2, 5000, -5000],
    [0.8, 5000, -5000],
    [0.9, 2000, -5000],
    [1.0, 0, -5000],
]


class TestPwlHelpers(unittest.TestCase):
    """Unit tests for _is_pwl_power and _parse_pwl_table helpers."""

    def test_scalar_float_not_pwl(self):
        self.assertFalse(_is_pwl_power(50.0))

    def test_scalar_int_not_pwl(self):
        self.assertFalse(_is_pwl_power(50))

    def test_list_is_pwl(self):
        self.assertTrue(_is_pwl_power([[0, 50, -50]]))

    def test_numpy_array_is_pwl(self):
        self.assertTrue(_is_pwl_power(np.array([[0, 50, -50]])))

    def test_parse_returns_correct_soc(self):
        soc, _, _ = _parse_pwl_table(EXAMPLE_PWL_TABLE)
        np.testing.assert_allclose(soc, [0.0, 0.1, 0.2, 0.8, 0.9, 1.0])

    def test_parse_returns_correct_p_charge(self):
        _, p_chg, _ = _parse_pwl_table(EXAMPLE_PWL_TABLE)
        np.testing.assert_allclose(p_chg, [5000, 5000, 5000, 5000, 2000, 0])

    def test_parse_returns_correct_p_discharge(self):
        # parser returns raw values; discharge column is <=0 as stored in the table
        _, _, p_dis = _parse_pwl_table(EXAMPLE_PWL_TABLE)
        np.testing.assert_allclose(p_dis, [0, -2000, -5000, -5000, -5000, -5000])

    def test_parse_raises_on_1d_input(self):
        with self.assertRaises(ValueError):
            _parse_pwl_table([0.0, 50.0, -50.0])

    def test_parse_raises_on_wrong_columns(self):
        with self.assertRaises(ValueError):
            _parse_pwl_table([[0.0, 50.0], [1.0, 0.0]])

    def test_parse_raises_on_non_monotone_first_col(self):
        with self.assertRaises(ValueError):
            _parse_pwl_table([[0.0, 50, -50], [0.5, 30, -30], [0.3, 0, -50]])


def _make_pwl_control_model(inputs, parameter):
    model = base_model(inputs, parameter)
    model = add_battery(model, inputs, parameter)

    def objective_function(model):
        return (model.sum_energy_cost * parameter['objective']['weight_energy']
                + model.sum_demand_cost * parameter['objective']['weight_demand']
                - model.sum_export_revenue * parameter['objective']['weight_export']
                + model.fuel_cost_total * parameter['objective']['weight_energy']
                + model.load_shed_cost_total
                + model.co2_total * parameter['objective']['weight_co2']
                + model.battery_cycle_cost_total)

    model.objective = Objective(rule=objective_function, sense=minimize,
                                doc='objective function')
    return model


class TestBatteryPwlOptimization(unittest.TestCase):
    """Integration tests: battery with PWL SOC-dependent power limits (LP/concave path)."""

    setupComplete = False
    # Both curves must be concave for the LP formulation.
    # Charge limit: flat then monotonically decreasing (non-increasing slopes).
    # Discharge limit (magnitude): fast rise then flat (non-increasing slopes).
    PWL_TABLE = [
        [0.0,  50,    0],   # SOC=0  : full charge, no discharge
        [0.2,  50,  -40],   # SOC=20%: full charge, 40 kW discharge
        [0.8,  40,  -50],   # SOC=80%: 40 kW charge, full discharge
        [0.9,  20,  -50],   # SOC=90%: charge tapers
        [1.0,   0,  -50],   # SOC=100%: no charging
    ]

    def setUp(self):
        if not self.setupComplete:
            self.runOptimization()

    def runOptimization(self):
        parameter = example.test_default_parameter()
        parameter = example.test_parameter_add_battery(parameter)
        parameter['batteries'][0]['power_charge'] = self.PWL_TABLE
        parameter['batteries'][0]['power_discharge'] = 50
        parameter['batteries'][0]['soc_initial'] = 0.5
        parameter['batteries'][0]['soc_final'] = False

        data = example.ts_inputs(parameter, load='B90', scale_load=150, scale_pv=100)
        output_list = default_output_list(parameter)
        solver_path = get_solver('cbc')

        smartDER = DOPER(model=_make_pwl_control_model,
                         parameter=parameter,
                         solver_path=solver_path,
                         output_list=output_list)
        res = smartDER.do_optimization(data)
        duration, objective, df, model, result, termination, parameter = res

        self.__class__.duration = duration
        self.__class__.objective = objective
        self.__class__.df = df
        self.__class__.model = model
        self.__class__.result = result
        self.__class__.termination = termination
        self.__class__.parameter = parameter
        self.__class__.setupComplete = True

    def test_optimization_completes(self):
        self.assertIsNotNone(self.objective, msg='PWL optimization did not return an objective')

    def test_model_has_pwl_charge_limit(self):
        self.assertTrue(hasattr(self.model, 'constraint_bat_pwl_charge_limit'),
                        msg='model missing constraint_bat_pwl_charge_limit')

    def test_model_has_pwl_discharge_limit(self):
        self.assertTrue(hasattr(self.model, 'constraint_bat_pwl_discharge_limit'),
                        msg='model missing constraint_bat_pwl_discharge_limit')

    def test_model_has_no_sos2_components(self):
        """LP path must not create SOS2 variables."""
        self.assertFalse(hasattr(self.model, 'bat_pwl_lambda'),
                         msg='LP path should not create bat_pwl_lambda')
        self.assertFalse(hasattr(self.model, 'bat_pwl_sos2'),
                         msg='LP path should not create bat_pwl_sos2')

    def test_charge_power_respects_pwl_limit(self):
        """Charge grid power must not exceed the SOC-dependent PWL limit."""
        b = list(self.model.batteries)[0]
        soc_pts = [row[0] for row in self.PWL_TABLE]
        p_chg_pts = [row[1] for row in self.PWL_TABLE]
        for ts in self.model.ts:
            soc = self.model.battery_soc[ts, b].value
            if soc is None:
                continue
            soc_clamped = max(soc_pts[0], min(soc_pts[-1], soc))
            p_max = float(np.interp(soc_clamped, soc_pts, p_chg_pts))
            p_chg = self.model.battery_charge_grid_power[ts, b].value
            self.assertLessEqual(p_chg, p_max + 1e-3,
                                 msg=f'charge power {p_chg:.2f} > PWL limit {p_max:.2f} at ts={ts}')

    def test_discharge_power_respects_pwl_limit(self):
        """Discharge grid power must not exceed the SOC-dependent PWL limit."""
        b = list(self.model.batteries)[0]
        soc_pts = [row[0] for row in self.PWL_TABLE]
        p_dis_pts = [-row[2] for row in self.PWL_TABLE]
        for ts in self.model.ts:
            soc = self.model.battery_soc[ts, b].value
            if soc is None:
                continue
            soc_clamped = max(soc_pts[0], min(soc_pts[-1], soc))
            p_max = float(np.interp(soc_clamped, soc_pts, p_dis_pts))
            p_dis = self.model.battery_discharge_grid_power[ts, b].value
            self.assertLessEqual(p_dis, p_max + 1e-3,
                                 msg=f'discharge power {p_dis:.2f} > PWL limit {p_max:.2f} at ts={ts}')

    def test_bat_power_charge_param_is_peak(self):
        """bat_power_charge param should hold the peak value from the PWL table."""
        b = list(self.model.batteries)[0]
        peak = max(row[1] for row in self.PWL_TABLE)
        self.assertAlmostEqual(float(self.model.bat_power_charge[b]), peak, places=4)

    def test_non_concave_raises(self):
        """A non-concave PWL table must raise ValueError."""
        from doper.models.basemodel import base_model
        parameter = example.test_default_parameter()
        parameter = example.test_parameter_add_battery(parameter)
        # Non-concave charge curve: slope increases at the last segment
        parameter['batteries'][0]['power_charge'] = [
            [0.0, 50,   0],
            [0.2, 50, -10],
            [0.8, 50, -50],
            [0.9, 20, -50],
            [1.0,  0, -50],
        ]
        parameter['batteries'][0]['power_discharge'] = 50
        data = example.ts_inputs(parameter, load='B90', scale_load=150, scale_pv=100)
        with self.assertRaises(ValueError):
            model = base_model(data, parameter)
            add_battery(model, data, parameter)


class TestBatteryScalarBackwardsCompat(unittest.TestCase):
    """Verify scalar power_charge still produces no PWL model components."""

    setupComplete = False

    def setUp(self):
        if not self.setupComplete:
            self.runOptimization()

    def runOptimization(self):
        parameter = example.test_default_parameter()
        parameter = example.test_parameter_add_battery(parameter)
        parameter['batteries'][0]['power_charge'] = 50

        data = example.ts_inputs(parameter, load='B90', scale_load=150, scale_pv=100)
        output_list = default_output_list(parameter)
        solver_path = get_solver('cbc')

        smartDER = DOPER(model=_make_pwl_control_model,
                         parameter=parameter,
                         solver_path=solver_path,
                         output_list=output_list)
        res = smartDER.do_optimization(data)
        duration, objective, df, model, result, termination, parameter = res

        self.__class__.objective = objective
        self.__class__.model = model
        self.__class__.setupComplete = True

    def test_optimization_completes(self):
        self.assertIsNotNone(self.objective)

    def test_no_pwl_components_created(self):
        self.assertFalse(hasattr(self.model, 'bat_pwl_lambda'),
                         msg='scalar battery should not create bat_pwl_lambda')
        self.assertFalse(hasattr(self.model, 'bat_pwl_sos2'),
                         msg='scalar battery should not create bat_pwl_sos2')


if __name__ == '__main__':
    unittest.main()
