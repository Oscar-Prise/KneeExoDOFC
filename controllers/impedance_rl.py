import numpy as np
import multiprocessing as mp
from queue import Empty
from .base import BaseController, Sensors, CtrlResult, RollingWindow
from .trt_worker import TRTWorker

class impedance_rl(BaseController):
    name = "impedance_rl"

    def __init__(self, engine_path: str, input_size: int, output_size: int, frame_len: int, fs: int = 100):
        self.engine_path = engine_path
        self.T = int(frame_len)
        self.fs = int(fs)

        self.input_size = int(input_size)   # C (gyro channels=2)
        self.output_size = int(output_size) # O (K, delta_q = 2)

        self.in_shape  = (1, self.input_size, self.T)  # (1,C,T)
        self.out_shape = (self.output_size,)            # (O,)

        self.x_r = RollingWindow((self.input_size, self.T))
        self.x_l = RollingWindow((self.input_size, self.T))

        self.last_out_r = np.zeros((self.output_size,), dtype=np.float32)
        self.last_out_l = np.zeros((self.output_size,), dtype=np.float32)

        self.tau = 0.02
        self.alpha = min(1.0, (1.0 / self.fs)/self.tau)

        self.in_q, self.out_q = mp.Queue(maxsize=1), mp.Queue(maxsize=1)
        self.worker = TRTWorker(self.in_q, self.out_q, self.engine_path, self.in_shape, self.out_shape)
        self.worker.daemon = True

        self.knee_r_last = 0.0
        self.knee_r_u_last = 0.0
        self.knee_l_last = 0.0
        self.knee_l_u_last = 0.0

        self.K_max = 40.0
        self.K_min = 0.0
        self.delta_q_max = np.deg2rad(15.0)

        self.K_r_filt = 0.0
        self.K_l_filt = 0.0
        self.delta_q_r_filt = 0.0
        self.delta_q_l_filt = 0.0

        self.thigh_gyR_filt = 0.0
        self.shank_gyR_filt = 0.0
        self.thigh_gyL_filt = 0.0
        self.shank_gyL_filt = 0.0

    def start(self):
        self.worker.start()

    def _drain(self, q):
        try:
            while True:
                q.get_nowait()
        except Empty:
            pass

    def _LPF(self, x_prev, x_raw):
        return x_prev + self.alpha * (x_raw - x_prev)

    def clip_action_change(self,prev_action, current_action, delta):
        lower_bound = prev_action - delta
        upper_bound = prev_action + delta
        clipped_action = np.clip(current_action, lower_bound, upper_bound)
        return clipped_action

    def step(self, s: Sensors) -> CtrlResult:
        # gyro (deg/s -> rad/s)
        thigh_gyR = float(s.imu_R1[5])
        shank_gyR = float(s.imu_R2[5])
        thigh_gyL = float(s.imu_L1[5])
        shank_gyL = float(s.imu_L2[5])

        knee_r_raw   = np.deg2rad(float(s.pos_R))
        knee_r_u_raw = np.deg2rad(float(s.vel_R))
        knee_l_raw   = np.deg2rad(float(s.pos_L))
        knee_l_u_raw = np.deg2rad(float(s.vel_L))

        # filter knee signals
        self.thigh_gyR_filt = self._LPF(self.thigh_gyR_filt, thigh_gyR)
        self.shank_gyR_filt = self._LPF(self.shank_gyR_filt, shank_gyR)
        self.thigh_gyL_filt = self._LPF(self.thigh_gyL_filt, thigh_gyL)
        self.shank_gyL_filt = self._LPF(self.shank_gyL_filt, shank_gyL)


        self.knee_r_last   = self._LPF(self.knee_r_last, knee_r_raw)
        self.knee_r_u_last = self._LPF(self.knee_r_u_last, knee_r_u_raw)
        self.knee_l_last   = self._LPF(self.knee_l_last, knee_l_raw)
        self.knee_l_u_last = self._LPF(self.knee_l_u_last, knee_l_u_raw)

        xr_last = np.array([thigh_gyR, shank_gyR], dtype=np.float32)  # (C,)
        xl_last = np.array([thigh_gyL, shank_gyL], dtype=np.float32)  # (C,)

        seq_r = self.x_r.push_last(xr_last)
        seq_l = self.x_l.push_last(xl_last)

        x_r = seq_r.reshape(1, self.input_size, self.T).astype(np.float32, copy=False)
        x_l = seq_l.reshape(1, self.input_size, self.T).astype(np.float32, copy=False)

        # --- single worker inference ---
        self._drain(self.out_q)
        try:
            self.in_q.put_nowait({"r": x_r, "l": x_l})
        except mp.queues.Full:
            pass

        y_r, y_l = self.last_out_r, self.last_out_l
        try:
            y_r, y_l = self.out_q.get(timeout=0.02)  # each (O,)
            self.last_out_r, self.last_out_l = y_r, y_l
        except Empty:
            pass

        # y[0]=stiffness action in [-1,1], y[1]=delta_q action in [-1,1]
        delta_q_r_raw = float(y_r[1]) * self.delta_q_max
        delta_q_l_raw = float(y_l[1]) * self.delta_q_max
        self.delta_q_r_filt = self._LPF(self.delta_q_r_filt, delta_q_r_raw)
        self.delta_q_l_filt = self._LPF(self.delta_q_l_filt, delta_q_l_raw)

        qref_r = self.knee_r_last + self.delta_q_r_filt
        qref_l = self.knee_l_last + self.delta_q_l_filt

        K_r_raw = self.K_min + (self.K_max - self.K_min) * (float(y_r[0]) + 1.0) * 0.5
        K_l_raw = self.K_min + (self.K_max - self.K_min) * (float(y_l[0]) + 1.0) * 0.5
        self.K_r_filt = self._LPF(self.K_r_filt, K_r_raw)
        self.K_l_filt = self._LPF(self.K_l_filt, K_l_raw)

        B_r = 0 * np.sqrt(max(self.K_r_filt, 0.0))
        B_l = 0 * np.sqrt(max(self.K_l_filt, 0.0))
        # print(self.knee_r_last - qref_r)
        dq_r = np.clip(self.knee_r_last - qref_r, np.deg2rad(-100), np.deg2rad(0))
        dq_l = np.clip(self.knee_l_last - qref_l, np.deg2rad(-100), np.deg2rad(0))
        knee_r_u_from_gyro = -self.thigh_gyR_filt + self.shank_gyR_filt
        knee_l_u_from_gyro = -self.thigh_gyL_filt + self.shank_gyL_filt

        tau_knee_r = -self.K_r_filt * dq_r - B_r * knee_r_u_from_gyro
        tau_knee_l = -self.K_l_filt * dq_l- B_l * knee_l_u_from_gyro 
        # if self.knee_r_last>0:
        #     tau_knee_r = 0
        # if self.knee_l_last>0:
        #     tau_knee_l = 0

        return CtrlResult(
            model_out_R=tau_knee_r, model_out_L=tau_knee_l,
            applied_R=float(tau_knee_r), applied_L=float(tau_knee_l),
            extra={"K_r": float(self.K_r_filt),
             "K_l": float(self.K_l_filt),
             "delta_q_r": float(self.delta_q_r_filt),
             "delta_q_l": float(self.delta_q_l_filt),
             }
        )

    def close(self):
        try:
            self.in_q.put_nowait(None)
        except Exception:
            pass
        try:
            self.worker.join(timeout=1.5)
        except Exception:
            pass
        for q in (self.out_q, self.in_q):
            try:
                q.close(); q.join_thread()
            except Exception:
                pass
