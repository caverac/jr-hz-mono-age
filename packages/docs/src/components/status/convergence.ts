/**
 * The numbers that compare the halos of the analysis at Level 3, the highest resolution of the
 * Auriga release, with the same halos at Level 4, its standard resolution. They are plain
 * functions of the two sets of records, so that the appendix of the paper on convergence and
 * the pages quote the same numbers. The numbers of one level alone are those of
 * `statusMetrics.ts`, evaluated on the records of that level.
 */

import type { HaloRecord, StatusData } from '@site/src/components/status/data'
import { between, upTo } from '@site/src/components/status/format'
import { ageRange, extent } from '@site/src/components/status/metrics'

/** The records of the same halos at the two levels. */
export interface Levels {
  /** At Level 4, the standard resolution of the release. */
  readonly coarse: StatusData
  /** At Level 3, the resolution of the analysis. */
  readonly fine: StatusData
}

/** Each halo of the analysis at Level 4 and at Level 3. */
function pairs(levels: Levels): readonly (readonly [HaloRecord, HaloRecord])[] {
  return levels.fine.halos.map((fine) => {
    const coarse = levels.coarse.halos.find((h) => h.label === fine.label)
    if (coarse === undefined) {
      throw new Error(`no record of ${fine.label} at Level 4`)
    }
    return [coarse, fine]
  })
}

/** The range over the halos of `of` of the youngest population at Level 3 over that at Level 4. */
function youngRatio(levels: Levels, of: (halo: HaloRecord) => number): string {
  return between(extent(pairs(levels).map(([coarse, fine]) => of(fine) / of(coarse))))
}

/** The difference of eta over 0-10 Gyr between the levels, in units of its combined error. */
function etaShift(coarse: HaloRecord, fine: HaloRecord): number {
  const [a, b] = [ageRange(coarse, 0, 10)?.eta, ageRange(fine, 0, 10)?.eta]
  if (a === undefined || b === undefined) {
    throw new Error(`${fine.label} has no eta over 0-10 Gyr at both levels`)
  }
  return Math.abs(b.value - a.value) / Math.hypot(a.err, b.err)
}

/** The numbers that the appendix on convergence quotes, by name. */
export const CONVERGENCE_METRICS = {
  youngHeightRatio: (l: Levels) => youngRatio(l, (h) => h.bins[0].measured.value),
  youngSigmaRatio: (l: Levels) => youngRatio(l, (h) => h.bins[0].sigmaZ.value),
  etaShiftMaxSigma: (l: Levels) =>
    upTo(Math.max(...pairs(l).map(([coarse, fine]) => etaShift(coarse, fine))), 1)
} satisfies Record<string, (l: Levels) => string>
