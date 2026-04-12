import { describe, it, expect } from 'vitest'
import {
  TURBO_LUT,
  turboColor,
  colorizeMask,
  findSegmentBBox,
  findSegmentBoundary,
  paintCircle,
  paintSquare,
  mergeSegments,
  decodeMaskFromPng,
} from './maskUtils'

describe('turboColor', () => {
  it('returns first color in LUT for segment 0', () => {
    const [r, g, b] = turboColor(0, 10)
    expect(r).toBe(Math.round(TURBO_LUT[0] * 255))
    expect(g).toBe(Math.round(TURBO_LUT[1] * 255))
    expect(b).toBe(Math.round(TURBO_LUT[2] * 255))
  })

  it('returns correct color for segment 1 with many segments', () => {
    // With new formula: segId / (numSegments - 1)
    // For segId=1, numSegments=10: idx = floor(1/9 * 255) = 28
    const [r, g, b] = turboColor(1, 10)
    const idx = 28
    expect(r).toBe(Math.round(TURBO_LUT[idx * 3] * 255))
    expect(g).toBe(Math.round(TURBO_LUT[idx * 3 + 1] * 255))
    expect(b).toBe(Math.round(TURBO_LUT[idx * 3 + 2] * 255))
  })

  it('returns last color in LUT for highest segment', () => {
    // With new formula: segId / (numSegments - 1)
    // For segId=256, numSegments=257: idx = floor(256/256 * 255) = 255
    const [r, g, b] = turboColor(256, 257)
    const idx = 255  // Last index in LUT
    expect(r).toBe(Math.round(TURBO_LUT[idx * 3] * 255))
    expect(g).toBe(Math.round(TURBO_LUT[idx * 3 + 1] * 255))
    expect(b).toBe(Math.round(TURBO_LUT[idx * 3 + 2] * 255))
  })
})

describe('colorizeMask', () => {
  it('creates ImageData with correct dimensions', () => {
    const mask = new Uint8Array([0, 1, 2, 1])
    const imageData = colorizeMask(mask, 2, 2, 2)
    expect(imageData.width).toBe(2)
    expect(imageData.height).toBe(2)
    expect(imageData.data.length).toBe(16)
  })

  it('sets alpha to 255 for all segments including segment 0', () => {
    const mask = new Uint8Array([0, 1])
    const imageData = colorizeMask(mask, 2, 1, 2)
    expect(imageData.data[3]).toBe(255)  // segment 0 alpha
    expect(imageData.data[7]).toBe(255)  // segment 1 alpha
  })
})

describe('findSegmentBBox', () => {
  it('returns null for non-existent segment', () => {
    const mask = new Uint8Array([1, 1, 2, 2])
    const bbox = findSegmentBBox(mask, 2, 2, 3)
    expect(bbox).toBeNull()
  })

  it('returns correct bounding box', () => {
    const mask = new Uint8Array([
      0, 1, 0,
      0, 1, 0,
      0, 0, 0,
    ])
    const bbox = findSegmentBBox(mask, 3, 3, 1)
    expect(bbox).toEqual({ minX: 1, maxX: 1, minY: 0, maxY: 1 })
  })

  it('handles multi-pixel segment', () => {
    const mask = new Uint8Array([
      1, 1, 0,
      1, 1, 0,
      0, 0, 0,
    ])
    const bbox = findSegmentBBox(mask, 3, 3, 1)
    expect(bbox).toEqual({ minX: 0, maxX: 1, minY: 0, maxY: 1 })
  })
})

describe('findSegmentBoundary', () => {
  it('returns empty array for non-existent segment', () => {
    const mask = new Uint8Array([1, 1, 2, 2])
    const boundary = findSegmentBoundary(mask, 2, 2, 3)
    expect(boundary).toEqual([])
  })

  it('finds boundary pixels of a segment', () => {
    const mask = new Uint8Array([
      1, 1, 0,
      1, 1, 0,
      0, 0, 0,
    ])
    const boundary = findSegmentBoundary(mask, 3, 3, 1)
    expect(boundary.length).toBeGreaterThan(0)
    const coords = boundary.map(p => `${p.x},${p.y}`)
    expect(coords).toContain('1,0')
    expect(coords).toContain('0,1')
    expect(coords).toContain('1,1')
  })
})

describe('paintCircle', () => {
  it('paints circle in center of mask', () => {
    const mask = new Uint8Array(9).fill(0)
    const bbox = paintCircle(mask, 3, 3, 1, 1, 1, 5)
    expect(mask[4]).toBe(5)
    expect(bbox).toEqual({ minX: 0, maxX: 2, minY: 0, maxY: 2 })
  })

  it('clips to mask boundaries', () => {
    const mask = new Uint8Array(9).fill(0)
    paintCircle(mask, 3, 3, 0, 0, 2, 5)
    expect(mask[0]).toBe(5)
  })
})

describe('paintSquare', () => {
  it('paints square in center of mask', () => {
    const mask = new Uint8Array(9).fill(0)
    const bbox = paintSquare(mask, 3, 3, 1, 1, 1, 5)
    expect(mask[4]).toBe(5)
    expect(bbox).toEqual({ minX: 0, maxX: 2, minY: 0, maxY: 2 })
  })

  it('clips to mask boundaries', () => {
    const mask = new Uint8Array(9).fill(0)
    paintSquare(mask, 3, 3, 0, 0, 2, 5)
    expect(mask[0]).toBe(5)
    expect(mask[1]).toBe(5)
    expect(mask[3]).toBe(5)
  })
})

describe('mergeSegments', () => {
  it('reassigns all source pixels to target', () => {
    const mask = new Uint8Array([1, 1, 2, 2, 1, 2])
    mergeSegments(mask, 1, 3)
    expect(mask[0]).toBe(3)
    expect(mask[1]).toBe(3)
    expect(mask[4]).toBe(3)
    expect(mask[2]).toBe(2)
    expect(mask[3]).toBe(2)
    expect(mask[5]).toBe(2)
  })
})

describe('decodeMaskFromPng', () => {
  it('extracts mask from ImageData', () => {
    const width = 3
    const height = 2
    const data = new Uint8ClampedArray(width * height * 4)
    data[0] = 1
    data[4] = 2
    data[8] = 0
    data[12] = 1
    data[16] = 3
    data[20] = 2
    
    const imageData = { width, height, data }
    const result = decodeMaskFromPng(imageData as ImageData)
    
    expect(result.width).toBe(3)
    expect(result.height).toBe(2)
    expect(result.maskData.length).toBe(6)
    expect(result.maskData[0]).toBe(1)
    expect(result.maskData[1]).toBe(2)
    expect(result.maskData[2]).toBe(0)
    expect(result.maskData[3]).toBe(1)
    expect(result.maskData[4]).toBe(3)
    expect(result.maskData[5]).toBe(2)
    // Max segment ID is 3, so numSegments should be 4 (segments 0, 1, 2, 3)
    expect(result.numSegments).toBe(4)
  })
})
