import unittest

from tools.inspect_alphaface_onnx import (
    _initializer_consumers,
    _shape_from_value_info,
    validate_android_contract,
)


class AndroidTensorContractTests(unittest.TestCase):
    @staticmethod
    def report():
        return {
            "inputs": [
                {"name": "target", "element_type": 1, "shape": ["batch", 3, 256, 256]},
                {"name": "source", "element_type": 1, "shape": [1, 512]},
            ],
            "outputs": [
                {"name": "output", "element_type": 1, "shape": ["batch", 3, 256, 256]},
            ],
        }

    def test_accepts_static_and_dynamic_batch_dimensions(self):
        validate_android_contract(self.report())

    def test_rejects_wrong_tensor_names(self):
        report = self.report()
        report["inputs"][0]["name"] = "image"
        with self.assertRaisesRegex(ValueError, "names mismatch"):
            validate_android_contract(report)

    def test_rejects_non_float_tensor(self):
        report = self.report()
        report["inputs"][1]["element_type"] = 6
        with self.assertRaisesRegex(ValueError, "must be FLOAT"):
            validate_android_contract(report)

    def test_accepts_symbolic_output_spatial_dimensions(self):
        report = self.report()
        report["outputs"][0]["shape"] = ["batch", 3, "batch", "Divoutput_dim_3"]
        validate_android_contract(report)

    def test_rejects_wrong_output_channel_count(self):
        report = self.report()
        report["outputs"][0]["shape"] = ["batch", 4, "height", "width"]
        with self.assertRaisesRegex(ValueError, "3 channels"):
            validate_android_contract(report)

    def test_rejects_unknown_output_spatial_dimension(self):
        report = self.report()
        report["outputs"][0]["shape"] = ["batch", 3, None, "width"]
        with self.assertRaisesRegex(ValueError, "invalid dynamic height"):
            validate_android_contract(report)

    def test_rejects_wrong_crop_dimensions(self):
        report = self.report()
        report["inputs"][0]["shape"] = ["batch", 3, 112, 112]
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            validate_android_contract(report)

    def test_rejects_unknown_batch_dimension(self):
        report = self.report()
        report["inputs"][1]["shape"] = [None, 512]
        with self.assertRaisesRegex(ValueError, "invalid batch"):
            validate_android_contract(report)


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
