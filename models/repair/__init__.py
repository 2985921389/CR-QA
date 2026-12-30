from .base_repair import BaseRepairModel
from .dummy_repair import DummyRepairModel
def build_repair_model(repair_type: str = "dummy", **kwargs):

    if repair_type == "dummy":
        return DummyRepairModel()
    if repair_type == "realesrgan":

        from .realesrgan_repair import RealESRGANRepairModel
        return RealESRGANRepairModel(**kwargs)
    raise ValueError(f"Unsupported repair_type: {repair_type}")
