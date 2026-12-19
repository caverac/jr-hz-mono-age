/** A resolution level of the Auriga release (Grand et al. 2017, Table 2). */
export type Level = 3 | 4

/** The z = 0 snapshot of each level: the release holds 64 snapshots at Level 3 and 128 at Level 4. */
const Z0_SNAPSHOT: Readonly<Record<Level, number>> = { 3: 63, 4: 127 }

/** The gravitational softening (kpc) of the star particles since z = 1 at each level (Grand et al. 2017, Table 2). */
export const SOFTENING_KPC: Readonly<Record<Level, number>> = { 3: 0.184, 4: 0.369 }

/** One Auriga halo at z = 0 and one level, as the Python package names its files. */
export interface Halo {
  readonly label: string
  readonly level: Level
  readonly stem: string
}

/** The halo `halo` of the Original suite at z = 0 and the level `level`. */
export function aurigaHalo(halo: number, level: Level): Halo {
  const snapshot = String(Z0_SNAPSHOT[level]).padStart(3, '0')
  return { label: `Au${halo}`, level, stem: `au${halo}-level${level}-Original-snap${snapshot}` }
}

/** The four halos of Palicio et al. (2025, Table 1) that the release also holds at Level 3. */
const SAMPLE = [16, 23, 24, 27]

/** The halos of the analysis, at Level 3. */
export const HALOS: readonly Halo[] = SAMPLE.map((halo) => aurigaHalo(halo, 3))

/** The same halos at Level 4, which the convergence check compares with Level 3. */
export const LEVEL4_HALOS: readonly Halo[] = SAMPLE.map((halo) => aurigaHalo(halo, 4))

/**
 * The color of the halo `label` in the charts of the docs, as the CSS custom property that
 * holds its light and dark steps (`src/css/viz.css`).
 */
export function haloColor(label: string): string {
  return `var(--viz-halo-${label.toLowerCase()})`
}

/** The halo shown first. */
export const DEFAULT_HALO = 'Au24'

/** Path of the portrait of `halo` under the static directories (`experiments auriga render`). */
export function portraitPath(halo: Halo): string {
  return `/figures/${halo.stem}-portrait.jpg`
}

/** Path of the star sample of `halo` without its extension (`experiments auriga render-data`). */
export function samplePath(halo: Halo): string {
  return `/data/auriga/${halo.stem}-stars`
}
