/**
 * Minimal 2-D tensor on a flat row-major array.
 * Column vectors are shape [n, 1]; scalars are [1, 1].
 */
export type Shape = readonly [rows: number, cols: number]

export interface Tensor {
  shape: Shape
  data: number[]
}

export function zeros(rows: number, cols: number): Tensor {
  return { shape: [rows, cols], data: new Array<number>(rows * cols).fill(0) }
}

export function tensor(rows: number, cols: number, data: number[]): Tensor {
  if (data.length !== rows * cols) {
    throw new Error(`tensor: expected ${rows * cols} entries, got ${data.length}`)
  }
  return { shape: [rows, cols], data: data.slice() }
}

/** Column vector [n, 1] from a plain array. */
export function colVector(values: number[]): Tensor {
  return { shape: [values.length, 1], data: values.slice() }
}

export function scalarTensor(v: number): Tensor {
  return { shape: [1, 1], data: [v] }
}

export function get(t: Tensor, r: number, c: number): number {
  return t.data[r * t.shape[1] + c]
}

export function set(t: Tensor, r: number, c: number, v: number): void {
  t.data[r * t.shape[1] + c] = v
}

export function clone(t: Tensor): Tensor {
  return { shape: t.shape, data: t.data.slice() }
}

export function matmul(a: Tensor, b: Tensor): Tensor {
  const [ar, ac] = a.shape
  const [br, bc] = b.shape
  if (ac !== br) throw new Error(`matmul: shape mismatch ${ar}x${ac} · ${br}x${bc}`)
  const out = zeros(ar, bc)
  for (let i = 0; i < ar; i++) {
    for (let k = 0; k < ac; k++) {
      const aik = a.data[i * ac + k]
      if (aik === 0) continue
      for (let j = 0; j < bc; j++) {
        out.data[i * bc + j] += aik * b.data[k * bc + j]
      }
    }
  }
  return out
}

export function transpose(t: Tensor): Tensor {
  const [r, c] = t.shape
  const out = zeros(c, r)
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) {
      out.data[j * r + i] = t.data[i * c + j]
    }
  }
  return out
}

function assertSameShape(a: Tensor, b: Tensor, op: string): void {
  if (a.shape[0] !== b.shape[0] || a.shape[1] !== b.shape[1]) {
    throw new Error(`${op}: shape mismatch ${a.shape.join('x')} vs ${b.shape.join('x')}`)
  }
}

export function add(a: Tensor, b: Tensor): Tensor {
  assertSameShape(a, b, 'add')
  return { shape: a.shape, data: a.data.map((v, i) => v + b.data[i]) }
}

export function hadamard(a: Tensor, b: Tensor): Tensor {
  assertSameShape(a, b, 'hadamard')
  return { shape: a.shape, data: a.data.map((v, i) => v * b.data[i]) }
}

export function mapTensor(t: Tensor, fn: (v: number) => number): Tensor {
  return { shape: t.shape, data: t.data.map(fn) }
}

/** target += src, in place. Used for gradient accumulation. */
export function addInto(target: Tensor, src: Tensor): void {
  assertSameShape(target, src, 'addInto')
  for (let i = 0; i < target.data.length; i++) target.data[i] += src.data[i]
}

export function scale(t: Tensor, s: number): Tensor {
  return { shape: t.shape, data: t.data.map((v) => v * s) }
}

export function maxAbs(t: Tensor): number {
  let m = 0
  for (const v of t.data) {
    const a = Math.abs(v)
    if (a > m || Number.isNaN(a)) m = a
  }
  return m
}
