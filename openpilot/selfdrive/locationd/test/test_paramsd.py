import random
import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import messaging
from openpilot.selfdrive.locationd.paramsd import retrieve_initial_vehicle_params, VehicleParamsLearner  # Clarity steer ratio fixed commit
from openpilot.selfdrive.locationd.models.car_kf import CarKalman, States # Clarity steer ratio fixed commit
from openpilot.common.params import Params
from opendbc.car.structs import car


def get_random_vehicle_parameters(CP):
  msg = messaging.new_message("vehicleParameters")
  msg.vehicleParameters.steerRatio = (random.random() + 0.5) * CP.steerRatio
  msg.vehicleParameters.stiffnessFactor = random.random()
  msg.vehicleParameters.angleOffsetAverageDeg = random.random()
  msg.vehicleParameters.debugFilterState.std = [random.random() for _ in range(CarKalman.P_initial.shape[0])]
  return msg


class TestParamsd(OpenpilotTestCase):
  def test_read_saved_params(self):
    params = Params()

    CP = car.CarParams(carFingerprint="HONDA_CIVIC", steerRatio=15.38)

    msg = get_random_vehicle_parameters(CP)
    params.put("LiveParametersV2", msg.to_bytes(), block=True)
    params.put("CarParamsPrevRoute", CP.to_bytes(), block=True)

    sr, sf, offset, p_init = retrieve_initial_vehicle_params(params, CP, replay=True, debug=True)
    np.testing.assert_allclose(sr, msg.vehicleParameters.steerRatio)
    np.testing.assert_allclose(sf, msg.vehicleParameters.stiffnessFactor)
    np.testing.assert_allclose(offset, msg.vehicleParameters.angleOffsetAverageDeg)
    np.testing.assert_equal(p_init.shape, CarKalman.P_initial.shape)
    np.testing.assert_allclose(np.diagonal(p_init), msg.vehicleParameters.debugFilterState.std)

  def test_angle_eps_steer_ratio_locked(self):
    CP = car.CarParams(carFingerprint="HONDA_CLARITY", steerRatio=16.5, rotationalInertiaPerMass=1.6,
                       wheelbase=2.75, centerToFront=1.1, tireStiffnessFrontPerMass=100., tireStiffnessRearPerMass=120.,
                       carFw=[car.CarParams.CarFw(ecu="eps", fwVersion=b"39990+TRW+A020\x00\x00")])
    learner = VehicleParamsLearner(CP, 14.0, 1.0, 0.0)

    # the lock target should always track CP.steerRatio, not a hardcoded constant
    assert learner.locked_steer_ratio == CP.steerRatio

    car_state = messaging.new_message("carState").carState
    car_state.vEgo = 20.0
    car_state.steeringAngleDeg = 10.0
    for i in range(500):
      learner.handle_log(i * 0.01, "carState", car_state)

    msg = learner.get_msg(True)
    np.testing.assert_allclose(learner.kf.x[States.STEER_RATIO].item(), CP.steerRatio, atol=1e-2)
    assert msg.vehicleParameters.steerRatio == CP.steerRatio
    assert msg.vehicleParameters.steerRatioValid
