export interface RegisteredPath {
  el: SVGPathElement
  length: number
}

const registry = new Map<string, RegisteredPath>()

/** Edge path elements registered by EdgeView so the AnimationDriver can sample points. */
export const pathRegistry = {
  register(id: string, el: SVGPathElement): void {
    registry.set(id, { el, length: el.getTotalLength() })
  },
  unregister(id: string): void {
    registry.delete(id)
  },
  get(id: string): RegisteredPath | undefined {
    return registry.get(id)
  },
}
