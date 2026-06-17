/** Display formatting for numbers shown on edges and in the explanation panel. */
export function formatNum(x: number): string {
  if (Number.isNaN(x)) return 'NaN'
  if (!Number.isFinite(x)) return x > 0 ? '∞' : '−∞'
  const a = Math.abs(x)
  if (a < 1e-12) return '0'
  let s: string
  if (a >= 0.001 && a < 1000) {
    s = Number(x.toPrecision(3)).toString()
  } else {
    s = x.toExponential(1)
  }
  return s.replace('-', '−')
}

/** True when a value should be rendered with a warning style. */
export function isPathological(x: number): boolean {
  return Number.isNaN(x) || !Number.isFinite(x)
}

const SUB = '₀₁₂₃₄₅₆₇₈₉'
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹'

/** 12 → '₁₂' */
export function toSub(n: number): string {
  return String(n)
    .split('')
    .map((d) => SUB[Number(d)] ?? d)
    .join('')
}

/** 12 → '¹²' */
export function toSup(n: number): string {
  return String(n)
    .split('')
    .map((d) => SUP[Number(d)] ?? d)
    .join('')
}

/** Wrap a formatted number in parentheses when negative, for readable products. */
export function parenNum(x: number): string {
  const s = formatNum(x)
  return x < 0 ? `(${s})` : s
}
