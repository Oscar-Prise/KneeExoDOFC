import os, sys, time, signal, atexit, gc, traceback
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import torch
import argparse
import enum

from controllers import build_controller
from controllers.base import Sensors
from utils.utils import RateKeeper
sys.path.insert(0, "/home/mmlkneejetson/Documents/Rajiv/Jetson_Teensy_Comms")
from teleplot import Teleplot
from Jetson_Teensy import JetsonCanInterface, Device, configure_can_interface


# ==============================
# Config
# ==============================
CONFIG = {
    "trial_name": "AB01_Ilseung_RD",
    "exo_on": True,
    "trigger_type": "typing",
    "frame_length": 95,
    "input_size": int(2),
    "output_size": int(2),
    "fs": 100,
    "side": "right",
    "scale": 1,

    "controller_name": "impedance_rl",
    # "controller_name": "TEST",
    "trt_engine_path": r"/home/mmlkneejetson/Documents/Knee_CTRL/tcn_model/studnet_tcn_1.trt",

    "can_channel": "can0",
    "teleplot_ip": "127.0.0.1",
    "teleplot_port": 47269,

    "teensy_id_left": 0x100,
    "teensy_id_right": 0x200,

    "torque_limit": 12.0,
    
    "print_every_s": 0.2,
}

class Side(enum.Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"

# ==============================
# Helpers
# ==============================
def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x

def imu6_zeros() -> np.ndarray:
    return np.zeros((6,), dtype=np.float32)

def pack_imu6_from_device(dev: Device, which: int) -> np.ndarray:
    if which == 1:
        a = dev.IMU1_accel_data[-1] if dev.IMU1_accel_data else (0.0, 0.0, 0.0)
        g = dev.IMU1_gyro_data[-1]  if dev.IMU1_gyro_data  else (0.0, 0.0, 0.0)
    else:
        a = dev.IMU2_accel_data[-1] if dev.IMU2_accel_data else (0.0, 0.0, 0.0)
        g = dev.IMU2_gyro_data[-1]  if dev.IMU2_gyro_data  else (0.0, 0.0, 0.0)
    return np.asarray([a[0], a[1], a[2], g[0], g[1], g[2]], dtype=np.float32)


def latest_pos_vel(dev: Device) -> Tuple[float, float]:
    pos = float(dev.Motor_pos_data[-1]) if dev.Motor_pos_data else 0.0
    vel = float(dev.Motor_vel_data[-1]) if dev.Motor_vel_data else 0.0
    return pos, vel


# ==============================
# Runner
# ==============================
class DualKneeRunner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.left_dev: Optional[Device] = None
        self.right_dev: Optional[Device] = None
        self.left_exo: Optional[JetsonCanInterface] = None
        self.right_exo: Optional[JetsonCanInterface] = None
        self.controller = None
        self._last_print = time.perf_counter()

    def setup(self):
        configure_can_interface(channel=self.cfg["can_channel"])
        self.tp = Teleplot(self.cfg["teleplot_ip"], self.cfg["teleplot_port"])

        self.left_dev = Device(teleplot_ip=self.cfg["teleplot_ip"], teleplot_port=self.cfg["teleplot_port"])
        self.right_dev = Device(teleplot_ip=self.cfg["teleplot_ip"], teleplot_port=self.cfg["teleplot_port"])

        self.left_exo = JetsonCanInterface(device_storage=self.left_dev, channel=self.cfg["can_channel"], teensy_id=self.cfg["teensy_id_left"])
        self.right_exo = JetsonCanInterface(device_storage=self.right_dev, channel=self.cfg["can_channel"], teensy_id=self.cfg["teensy_id_right"])

        print(f"Initializing Left Exoskeleton (ID {hex(self.cfg['teensy_id_left'])})...")
        self.left_exo.connect()
        print(f"Initializing Right Exoskeleton (ID {hex(self.cfg['teensy_id_right'])})...")
        self.right_exo.connect()

        self.controller = build_controller(
            self.cfg["controller_name"],
            engine_path=self.cfg["trt_engine_path"],
            input_size=self.cfg["input_size"],
            output_size=self.cfg["output_size"],
            frame_len=self.cfg["frame_length"],
            fs=self.cfg["fs"]
        )
        # self.controller = build_controller(self.cfg["controller_name"])
        self.controller.start()

        try:
            t0 = time.perf_counter()
            self.left_exo.set_reference_time(t0)
            self.right_exo.set_reference_time(t0)
        except Exception:
            pass

        print("\n--- Dual Knee Exo Control Loop Started ---")
        print(f"Teleplot: {self.cfg['teleplot_ip']}:{self.cfg['teleplot_port']}")
        print("Press Ctrl+C to stop.")

    def shutdown(self):
        # torque 0
        try:
            if self.left_exo:  self.left_exo.setTorque(0.0)
            if self.right_exo: self.right_exo.setTorque(0.0)
        except Exception as e:
            print(f"[Shutdown] setTorque(0) failed: {e}")

        time.sleep(0.1)

        # close
        try:
            if self.left_exo: self.left_exo.close()
        except Exception as e:
            print(f"[Shutdown] left_exo.close failed: {e}")

        try:
            if self.right_exo: self.right_exo.close()
        except Exception as e:
            print(f"[Shutdown] right_exo.close failed: {e}")

        try:
            if self.controller: self.controller.close()
        except Exception as e:
            print(f"[Shutdown] controller.close failed: {e}")

        try:
            gc.enable()
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

        print("System Shutdown Complete.")

    def run(self):
        if self.cfg["trigger_type"] == "typing":
            _ = input("Press Enter to start...\n")
        elif self.cfg["trigger_type"] == "mocap":
            print("[WARN] mocap trigger not wired here. Starting immediately.")

        side = Side(self.cfg["side"])  # validate

        rk = RateKeeper(self.cfg["fs"])
        rk.start()
        LOG_DIVIDER = 4
        while True:
            overrun, t_sched, k = rk.wait()

            use_left = side in (Side.LEFT, Side.BOTH)
            use_right = side in (Side.RIGHT, Side.BOTH)

            if use_left:
                self.left_exo.getParameters()
            if use_right:
                self.right_exo.getParameters()

            pos_L = vel_L = 0.0
            pos_R = vel_R = 0.0
            imu_L1 = imu_L2 = imu6_zeros()
            imu_R1 = imu_R2 = imu6_zeros()

            if use_left:
                pos_L, vel_L = latest_pos_vel(self.left_dev)
                imu_L1 = pack_imu6_from_device(self.left_dev, which=1)
                imu_L2 = pack_imu6_from_device(self.left_dev, which=2)

            if use_right:
                pos_R, vel_R = latest_pos_vel(self.right_dev)
                imu_R1 = pack_imu6_from_device(self.right_dev, which=1)
                imu_R2 = pack_imu6_from_device(self.right_dev, which=2)
            s = Sensors(
                imu_L1=imu_L1,
                imu_L2=imu_L2,
                imu_R1=imu_R1,
                imu_R2=imu_R2,
                pos_L=pos_L,
                pos_R=pos_R,
                vel_L=vel_L,
                vel_R=vel_R,
            )
            
            r = self.controller.step(s)
            cmd_L = float(r.applied_L) if use_left else 0.0
            cmd_R = float(r.applied_R) if use_right else 0.0

            if not self.cfg["exo_on"]:
                cmd_L = 0.0
                cmd_R = 0.0
            
            cmd_L = cmd_L*self.cfg["scale"]
            cmd_R = cmd_R*self.cfg["scale"]

            cmd_L = clamp(cmd_L, -self.cfg["torque_limit"], self.cfg["torque_limit"])
            cmd_R = clamp(cmd_R, -self.cfg["torque_limit"], self.cfg["torque_limit"])

            if use_left:
                self.left_exo.setTorque(cmd_L)
            if use_right:
                self.right_exo.setTorque(cmd_R)

            now = time.perf_counter()

            if k % LOG_DIVIDER == 0:
                try:
                    knee_r_raw   = float(s.pos_R)
                    knee_r_u_raw = float(s.vel_R)
                    knee_l_raw   = float(s.pos_L)
                    knee_l_u_raw = float(s.vel_L)

                    K_r = r.extra.get("K_r", 0.0)
                    K_l = r.extra.get("K_l", 0.0)
                    delta_q_r = r.extra.get("delta_q_r", 0.0)
                    delta_q_l = r.extra.get("delta_q_l", 0.0)

                    self.tp.sendValue("model_out_R", r.model_out_R)
                    self.tp.sendValue("model_out_L", r.model_out_L)
                    self.tp.sendValue("applied_R", cmd_R)
                    self.tp.sendValue("applied_L", cmd_L)
                    
                    self.tp.sendValue("K_r", K_r)
                    self.tp.sendValue("K_l", K_l)
                    self.tp.sendValue("delta_q_r", delta_q_r)
                    self.tp.sendValue("delta_q_l", delta_q_l)

                    # self.tp.sendValue("thigh_gyR", thigh_gyR)
                    # self.tp.sendValue("shank_gyR", shank_gyR)
                    # self.tp.sendValue("thigh_gyL", thigh_gyL)
                    # self.tp.sendValue("shank_gyL", shank_gyL)

                    self.tp.sendValue("knee_r_raw", knee_r_raw)
                    self.tp.sendValue("knee_r_u_raw", knee_r_u_raw)
                    self.tp.sendValue("knee_l_raw", knee_l_raw)
                    self.tp.sendValue("knee_l_u_raw", knee_l_u_raw)

                except Exception:
                    pass

            # if now - self._last_print >= self.cfg["print_every_s"]:
            #     print(f"[k={k}] side={side.value} overrun={overrun} "
            #         f"cmd_L={cmd_L:+.3f} cmd_R={cmd_R:+.3f} exo_on={self.cfg['exo_on']}")
            #     self._last_print = now



_RUNNER: Optional[DualKneeRunner] = None

def _handle_signal(sig, frame):
    global _RUNNER
    print(f"\nSignal {sig} received. Shutting down...")
    try:
        if _RUNNER:
            _RUNNER.shutdown()
    finally:
        sys.exit(0)


def main():
    global _RUNNER
    runner = DualKneeRunner(CONFIG)
    _RUNNER = runner

    atexit.register(runner.shutdown)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    gc.disable()
    try:
        runner.setup()
        runner.run()
    except KeyboardInterrupt:
        print("KeyboardInterrupt received.")
    except Exception as e:
        print(f"[MAIN ERROR] {e}")
        traceback.print_exc()
    finally:
        runner.shutdown()
        gc.enable()
        gc.collect()


if __name__ == "__main__":
    main()
