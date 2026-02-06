from .gyro1ch_trt import Gyro1ChTRT
from .dofc import DOFC
from .test import TEST
from .impedance_rl import impedance_rl

REGISTRY = {
    Gyro1ChTRT.name: Gyro1ChTRT,
    DOFC.name: DOFC,
    TEST.name: TEST,
    impedance_rl.name: impedance_rl,
}

def build_controller(name: str, **kwargs):
    cls = REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown controller: {name}")
    return cls(**kwargs)
