# controllers/trt_worker.py
import multiprocessing as mp
from queue import Empty, Full
import numpy as np
import torch
import tensorrt as trt

class TRTWorker(mp.Process):
    def __init__(self, in_q, out_q, engine_path, in_shape, out_shape):
        super().__init__()
        self.in_q = in_q
        self.out_q = out_q
        self.engine_path = engine_path
        self.in_shape = tuple(in_shape)   # (1,C,T)
        self.out_shape = tuple(out_shape) # (O,)

    # --------- TRT API compatibility helpers ---------
    def _has_tensor_api(self, engine):
        return hasattr(engine, "num_io_tensors") and hasattr(engine, "get_tensor_name")

    def _find_io_binding_indices(self, engine):
        """Older TRT binding API: returns (in_idx, out_idx)."""
        # TRT versions differ: num_bindings vs get_nb_bindings()
        if hasattr(engine, "num_bindings"):
            nb = engine.num_bindings
        else:
            nb = engine.get_nb_bindings()

        in_idx = out_idx = None
        for i in range(nb):
            if engine.binding_is_input(i):
                in_idx = i
            else:
                out_idx = i
        if in_idx is None or out_idx is None:
            raise RuntimeError("TRT binding API: failed to locate 1 input / 1 output binding.")
        return in_idx, out_idx

    def _find_io_tensor_names(self, engine):
        """Newer TRT tensor I/O API: returns (input_name, output_name)."""
        input_name = output_name = None
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)  # trt.TensorIOMode.INPUT / OUTPUT
            if mode == trt.TensorIOMode.INPUT:
                input_name = name
            elif mode == trt.TensorIOMode.OUTPUT:
                output_name = name
        if input_name is None or output_name is None:
            raise RuntimeError("TRT tensor API: failed to locate 1 input / 1 output tensor.")
        return input_name, output_name

    def run(self):
        try:
            torch.cuda.set_device(0)
        except Exception:
            pass

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        with open(self.engine_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        if engine is None:
            print("[TRTWorker] Engine load failed")
            return

        context = engine.create_execution_context()

        # batched shapes: input (2,C,T), output (2,O)
        b_in_shape  = (2, self.in_shape[1], self.in_shape[2])
        b_out_shape = (2, self.out_shape[0])

        d_in  = torch.empty(b_in_shape,  dtype=torch.float32, device="cuda")
        d_out = torch.empty(b_out_shape, dtype=torch.float32, device="cuda")

        # --------- Path A: New tensor I/O API ---------
        if self._has_tensor_api(engine):
            in_name, out_name = self._find_io_tensor_names(engine)

            # set input shape for dynamic engines
            try:
                context.set_input_shape(in_name, b_in_shape)
            except Exception:
                # some TRT versions use set_tensor_shape
                try:
                    context.set_tensor_shape(in_name, b_in_shape)
                except Exception:
                    pass

            # bind device pointers
            try:
                context.set_tensor_address(in_name, int(d_in.data_ptr()))
                context.set_tensor_address(out_name, int(d_out.data_ptr()))
            except Exception as e:
                raise RuntimeError(f"Failed to set tensor addresses: {e}")

            # warmup
            d_in.zero_()
            for _ in range(5):
                context.execute_async_v3(stream_handle=0) if hasattr(context, "execute_async_v3") else context.execute_v2([])

            # loop
            while True:
                data = self.in_q.get()
                if data is None:
                    break

                x_r = data.get("r", None)
                x_l = data.get("l", None)
                if x_r is None or x_l is None:
                    continue

                if x_r.dtype != np.float32:
                    x_r = x_r.astype(np.float32, copy=False)
                if x_l.dtype != np.float32:
                    x_l = x_l.astype(np.float32, copy=False)

                x = np.stack([x_r[0], x_l[0]], axis=0)  # (2,C,T)
                d_in.copy_(torch.from_numpy(x), non_blocking=False)

                # execute
                if hasattr(context, "execute_async_v3"):
                    context.execute_async_v3(stream_handle=0)
                else:
                    # fallback if only execute_v2 exists; addresses already set so v2 often still works
                    context.execute_v2([])

                y = d_out.detach().cpu().numpy().astype(np.float32, copy=True)  # (2,O)
                y_r, y_l = y[0], y[1]

                try:
                    while True:
                        self.out_q.get_nowait()
                except Empty:
                    pass

                try:
                    self.out_q.put_nowait((y_r, y_l))
                except Full:
                    pass

            print("[TRTWorker] exit")
            return

        # --------- Path B: Old binding API ---------
        in_idx, out_idx = self._find_io_binding_indices(engine)

        # set binding shape if possible (dynamic)
        try:
            context.set_binding_shape(in_idx, b_in_shape)
        except Exception:
            pass

        bindings = [0] * (engine.num_bindings if hasattr(engine, "num_bindings") else engine.get_nb_bindings())
        bindings[in_idx]  = int(d_in.data_ptr())
        bindings[out_idx] = int(d_out.data_ptr())

        # warmup
        d_in.zero_()
        for _ in range(5):
            context.execute_v2(bindings=bindings)

        while True:
            data = self.in_q.get()
            if data is None:
                break

            x_r = data.get("r", None)
            x_l = data.get("l", None)
            if x_r is None or x_l is None:
                continue

            if x_r.dtype != np.float32:
                x_r = x_r.astype(np.float32, copy=False)
            if x_l.dtype != np.float32:
                x_l = x_l.astype(np.float32, copy=False)

            x = np.stack([x_r[0], x_l[0]], axis=0)  # (2,C,T)
            d_in.copy_(torch.from_numpy(x), non_blocking=False)

            context.execute_v2(bindings=bindings)

            y = d_out.detach().cpu().numpy().astype(np.float32, copy=True)
            y_r, y_l = y[0], y[1]

            try:
                while True:
                    self.out_q.get_nowait()
            except Empty:
                pass

            try:
                self.out_q.put_nowait((y_r, y_l))
            except Full:
                pass

        print("[TRTWorker] exit")
