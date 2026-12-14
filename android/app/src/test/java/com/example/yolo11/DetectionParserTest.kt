package com.example.yolo11

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DetectionParserTest {
    @Test fun endToEnd_filtersLowConfidenceAndUsesClassLabel() {
        val result = DetectionParser.parseEndToEnd(arrayOf(floatArrayOf(1f, 2f, 3f, 4f, .7f, 1f), floatArrayOf(0f, 0f, 1f, 1f, .2f, 0f)), listOf("cat", "dog"), .25f)
        assertEquals(1, result.size); assertEquals("dog", result.single().label)
    }

    @Test fun rawScores_performsClassAwareNms() {
        val output = arrayOf(
            floatArrayOf(100f, 102f, 101f), floatArrayOf(100f, 102f, 101f),
            floatArrayOf(40f, 40f, 40f), floatArrayOf(40f, 40f, 40f),
            floatArrayOf(.9f, .8f, .1f), floatArrayOf(.1f, .1f, .95f)
        )
        val result = DetectionParser.parseRawScores(output, listOf("a", "b"), .25f, .5f)
        assertEquals(2, result.size)
        assertTrue(result.any { it.classId == 0 && it.score == .9f })
        assertTrue(result.any { it.classId == 1 && it.score == .95f })
    }

    @Test fun coordinateMapping_removesLetterboxPaddingAndClamps() {
        val detection = Detection(0f, 140f, 640f, 500f, .9f, 0, "object")
        val mapped = CoordinateMapper.mapToSource(detection, Letterbox(.5f, 0f, 140f), 1280, 720)
        assertEquals(0f, mapped.left); assertEquals(0f, mapped.top)
        assertEquals(1280f, mapped.right); assertEquals(720f, mapped.bottom)
    }
}
