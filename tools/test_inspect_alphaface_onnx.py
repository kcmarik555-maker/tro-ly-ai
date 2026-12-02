import unittest

from tools.inspect_alphaface_onnx import _initializer_consumers, _shape_from_value_info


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

    def test_reports_nodes_consuming_candidate_initializer(self):
        nodes = [
            {"op_type": "MatMul", "name": "projection", "inputs": ["embedding", "ema.weight"], "outputs": ["projected"]},
            {"op_type": "Relu", "name": "activation", "inputs": ["projected"], "outputs": ["result"]},
        ]
        result = _initializer_consumers({"ema.weight"}, nodes)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["initializer"], "ema.weight")
        self.assertEqual(result[0]["consumer_nodes"][0]["op_type"], "MatMul")
        self.assertEqual(result[0]["consumer_nodes"][0]["outputs"], ["projected"])


if __name__ == "__main__":
    unittest.main()
