package com.example.yolo11

import org.junit.Assert.*
import org.junit.Test

class BenchmarkStatsTest {
    @Test fun repeatStatisticsUseRoundFpsAndSampleStandardDeviation() {
        val result = BenchmarkRepeatStats.from(listOf(
            BenchmarkStats.from(listOf(10_000_000L, 90_000_000L)),
            BenchmarkStats.from(listOf(100_000_000L, 100_000_000L))))
        assertEquals(2, result.count)
        assertEquals(15.0, result.fps.mean!!, 1e-9)
        assertEquals(kotlin.math.sqrt(50.0), result.fps.std!!, 1e-9)
        assertEquals("15.00±7.07", result.fps.display())
        assertEquals("75.00±35.36", result.meanMs.display())
        assertEquals("95.00±7.07", result.p95Ms.display())
    }
    @Test fun unavailableStdIsNotReportedAsZero() {
        val empty = BenchmarkRepeatStats.from(emptyList())
        assertNull(empty.fps.mean)
        assertNull(empty.fps.std)
        assertEquals("—", empty.fps.display())
        val single = BenchmarkRepeatStats.from(listOf(BenchmarkStats.from(listOf(100_000_000L))))
        assertEquals("10.00±—", single.fps.display())
        assertNull(single.fps.std)
        assertEquals("10.00±0.00", BenchmarkMeanStd.from(listOf(10.0, 10.0)).display())
    }
    @Test fun fpsUsesTotalTimeInsteadOfAveragingInstantaneousFps() {
        val stats = BenchmarkStats.from(listOf(10_000_000L, 90_000_000L))
        assertEquals(20.0, stats.fps, 0.00001)
        assertEquals(50.0, stats.meanMs, 0.00001)
        assertEquals(90.0, stats.p95Ms, 0.00001)
    }
    @Test fun emptyRunHasFiniteZeroStatistics() {
        val stats = BenchmarkStats.from(emptyList())
        assertEquals(0, stats.count)
        assertEquals(0.0, stats.fps, 0.0)
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsInvalidTiming() {
        BenchmarkStats.from(listOf(0L))
    }
    @Test(expected = IllegalArgumentException::class) fun rejectsNanConfidence() {
        BenchmarkConfig(confidence = Float.NaN)
    }
}
