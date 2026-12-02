import unittest

from tools.inspect_alphaface_onnx import _shape_from_value_info


class DimensionInspectionTests(unittest.TestCase):
    def test_preserves_fixed_dynamic_and_unknown_dimensions(self):
        class Dim:
            def __init__(self, value=None, param=None):
                self.dim_value = value or 0
                self.dim_param = param or ""
            def HasField(self, name):
                return (name == "dim_value" and self.dim_value > 0) or (
                    name == "dim_param" and bool(self.dim_param)
                )

        class Shape:
            dim = [Dim(value=1), Dim(param="batch"), Dim()]
        class Tensor:
            shape = Shape()
        class Type:
            tensor_type = Tensor()
        class ValueInfo:
            type = Type()

        self.assertEqual(_shape_from_value_info(ValueInfo()), [1, "batch", None])


if __name__ == "__main__":
    unittest.main()
