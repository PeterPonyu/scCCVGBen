__version__ = "0.1.3"

try:
    from .models import ScCCVGBenModel, ENCODER_REGISTRY
except ImportError:
    pass
