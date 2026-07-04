from .render_node import TrellisNativeTurntable

NODE_CLASS_MAPPINGS = {
    "TrellisNativeTurntable": TrellisNativeTurntable,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TrellisNativeTurntable": "Trellis Native Turntable",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
