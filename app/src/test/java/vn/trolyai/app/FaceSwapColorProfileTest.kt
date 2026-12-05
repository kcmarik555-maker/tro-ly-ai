package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Test

class FaceSwapColorProfileTest {
    @Test
    fun pqTransferIsRecognizedAsHdr() {
        val profile = FaceSwapColorProfile(
            FaceSwapColorProfile.Matrix.BT2020_NCL,
            FaceSwapColorProfile.Range.LIMITED,
            android.media.MediaFormat.COLOR_TRANSFER_ST2084
        )
        assertEquals(true, profile.isHdrTransfer())
    }

    @Test
    fun hlgTransferIsRecognizedAsHdr() {
        val profile = FaceSwapColorProfile(
            FaceSwapColorProfile.Matrix.BT2020_NCL,
            FaceSwapColorProfile.Range.LIMITED,
            android.media.MediaFormat.COLOR_TRANSFER_HLG
        )
        assertEquals(true, profile.isHdrTransfer())
    }

    @Test
    fun sdrTransferIsNotClassifiedAsHdr() {
        val profile = FaceSwapColorProfile(
            FaceSwapColorProfile.Matrix.BT709,
            FaceSwapColorProfile.Range.LIMITED,
            android.media.MediaFormat.COLOR_TRANSFER_SDR_VIDEO
        )
        assertEquals(false, profile.isHdrTransfer())
    }

    @Test
    fun bt601LimitedUsesLegacyCoefficients() {
        val c = FaceSwapColorProfile(FaceSwapColorProfile.Matrix.BT601, FaceSwapColorProfile.Range.LIMITED, null).coefficients()
        assertEquals(16f / 255f, c.yOffset, 0.000001f)
        assertEquals(1.164383f, c.yScale, 0.000001f)
        assertEquals(1.596027f, c.redV, 0.000001f)
        assertEquals(2.017232f, c.blueU, 0.000001f)
    }

    @Test
    fun bt709LimitedUsesDifferentLumaChromaMatrix() {
        val c = FaceSwapColorProfile(FaceSwapColorProfile.Matrix.BT709, FaceSwapColorProfile.Range.LIMITED, null).coefficients()
        assertEquals(1.792741f, c.redV, 0.000001f)
        assertEquals(-0.213249f, c.greenU, 0.000001f)
        assertEquals(-0.532909f, c.greenV, 0.000001f)
        assertEquals(2.112402f, c.blueU, 0.000001f)
    }

    @Test
    fun fullRangeDoesNotApplyLimitedLumaOffsetOrScale() {
        val c = FaceSwapColorProfile(FaceSwapColorProfile.Matrix.BT709, FaceSwapColorProfile.Range.FULL, null).coefficients()
        assertEquals(0f, c.yOffset, 0f)
        assertEquals(1f, c.yScale, 0f)
        assertEquals(1.5748f, c.redV, 0.000001f)
    }

    @Test
    fun bt2020NclHasDedicatedCoefficients() {
        val c = FaceSwapColorProfile(FaceSwapColorProfile.Matrix.BT2020_NCL, FaceSwapColorProfile.Range.FULL, null).coefficients()
        assertEquals(1.4746f, c.redV, 0.000001f)
        assertEquals(1.8814f, c.blueU, 0.000001f)
    }
}
