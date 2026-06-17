import { AnimationDriver } from './AnimationDriver'
import { useAppStore } from '../state/store'

export const animationDriver = new AnimationDriver(useAppStore)
