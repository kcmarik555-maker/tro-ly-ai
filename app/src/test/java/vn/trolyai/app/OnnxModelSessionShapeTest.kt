package vn.trolyai.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OnnxModelSessionShapeTest {
    @Test
    fun acceptsDynamicDimensionsInExpectedContract() {
        assertTrue(onnxExpectedShapeIsValid(longArrayOf(-1, 3, 256, 256)))
        assertTrue(onnxExpectedShapeIsValid(longArrayOf(-1, 512)))
    }

    @Test
    fun rejectsZeroAndOtherNegativeExpectedDimensions() {
        assertFalse(onnxExpectedShapeIsValid(longArrayOf(1, 0, 256, 256)))
        assertFalse(onnxExpectedShapeIsValid(longArrayOf(1, -2, 256, 256)))
        assertFalse(onnxExpectedShapeIsValid(longArrayOf()))
    }

    @Test
    fun acceptsStaticAlphaFaceSpatialDimensionsWithDynamicBatch() {
        assertTrue(
            onnxShapeMatches(
                longArrayOf(-1, 3, 256, 256),
                longArrayOf(-1, 3, 256, 256)
            )
        )
    }

    @Test
    fun acceptsDynamicBatchWhenContractUsesWildcard() {
        assertTrue(
            onnxShapeMatches(
                longArrayOf(-1, 512),
                longArrayOf(-1, 512)
            )
        )
    }

    @Test
    fun acceptsDynamicOutputSpatialDimensionsWhenRuntimeChecksThem() {
        assertTrue(
            onnxShapeMatches(
                longArrayOf(-1, 3, -1, -1),
                longArrayOf(-1, 3, -1, -1)
            )
        )
    }

    @Test
    fun rejectsWrongFixedDimensionAndRank() {
        assertFalse(
            onnxShapeMatches(
                longArrayOf(-1, 3, 224, 224),
                longArrayOf(-1, 3, 256, 256)
            )
        )
        assertFalse(
            onnxShapeMatches(
                longArrayOf(-1, 512),
                longArrayOf(-1, 3, 512)
            )
        )
    }
}
