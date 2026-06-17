import { describe, expect, it } from 'vitest'
import { addInto, colVector, get, hadamard, matmul, tensor, transpose } from './tensor'

describe('tensor', () => {
  it('matmul computes 2x3 · 3x1', () => {
    const a = tensor(2, 3, [1, 2, 3, 4, 5, 6])
    const b = colVector([1, 0, -1])
    const c = matmul(a, b)
    expect(c.shape).toEqual([2, 1])
    expect(c.data).toEqual([1 - 3, 4 - 6])
  })

  it('transpose flips indices', () => {
    const a = tensor(2, 3, [1, 2, 3, 4, 5, 6])
    const t = transpose(a)
    expect(t.shape).toEqual([3, 2])
    expect(get(t, 2, 1)).toBe(6)
    expect(get(t, 0, 1)).toBe(4)
  })

  it('matmul throws on shape mismatch', () => {
    expect(() => matmul(tensor(2, 2, [1, 2, 3, 4]), colVector([1, 2, 3]))).toThrow()
  })

  it('hadamard and addInto', () => {
    const a = colVector([1, 2])
    const b = colVector([3, 4])
    expect(hadamard(a, b).data).toEqual([3, 8])
    addInto(a, b)
    expect(a.data).toEqual([4, 6])
  })
})
