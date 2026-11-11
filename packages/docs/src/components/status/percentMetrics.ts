/**
 * The agreement of two heights as the paper quotes it. The figures plot the logarithm of a
 * ratio of heights, so the text gives the same quantity as a percentage, 100 ln(a / b): "a is
 * within 8 percent of b" rather than "a / b is 0.92 to 1.04". A set of ratios, such as the
 * tracer over the measured height of every population, gives one metric per form of
 * `PERCENT_FORMS`, named after the set and the form (`sumMixtureWithinPercent`).
 */

import { signed, upTo } from '@site/src/components/status/format'
import { extent, median } from '@site/src/components/status/metrics'

/** The ratios of heights that one statement of the paper is about. */
export type RatioSet<T> = (data: T) => readonly number[]

/** `ratio` as the paper quotes it: 100 ln(ratio), in percent. */
export function logPercent(ratio: number): number {
  return 100 * Math.log(ratio)
}

/** The finite ratios of `ratios` as percentages, which must be at least one. */
function percents(ratios: readonly number[]): readonly number[] {
  const finite = ratios.filter(Number.isFinite).map(logPercent)
  if (finite.length === 0) {
    throw new Error('no finite ratio to quote as a percentage')
  }
  return finite
}

/**
 * `values`, which must all lie on the side `side` of 0, without their sign. A value on the other
 * side is an error, because the text that calls the metric says "below" or "above" in words.
 */
function distances(values: readonly number[], side: -1 | 1): readonly number[] {
  if (values.some((value) => side * value < 0)) {
    throw new Error(`a value lies ${side < 0 ? 'above' : 'below'} 0: ${values.join(', ')}`)
  }
  return values.map(Math.abs)
}

/** The bound on `values`, rounded up to a whole percentage: `$8$ percent`. */
function bound(values: readonly number[]): string {
  return `${upTo(Math.max(...values), 0)} percent`
}

/** The forms in which the paper quotes a set of ratios of heights, by the suffix of the metric. */
export const PERCENT_FORMS = {
  /** The bound on the distance of every ratio from 1: "within `$8$ percent`". */
  WithinPercent: (ratios: readonly number[]) => bound(percents(ratios).map(Math.abs)),
  /** The bound on ratios that are all below 1: "up to `$8$ percent` below". */
  PercentBelow: (ratios: readonly number[]) => bound(distances(percents(ratios), -1)),
  /** The bound on ratios that are all above 1: "up to `$5$ percent` above". */
  PercentAbove: (ratios: readonly number[]) => bound(distances(percents(ratios), 1)),
  /** The signed range of the ratios, without the word percent, for a column of a table. */
  PercentRange: (ratios: readonly number[]) => {
    const [lo, hi] = extent(percents(ratios))
    return `${signed(lo, 0)} to ${signed(hi, 0)}`
  },
  /** The signed median of the ratios: `$-9$ percent`. */
  MedianPercent: (ratios: readonly number[]) => `${signed(logPercent(median(ratios)), 0)} percent`,
  /** The signed median of the ratios, without the word percent, for a column of a table. */
  MedianPercentValue: (ratios: readonly number[]) => signed(logPercent(median(ratios)), 0),
  /** The distance of a median that is below 1: "a median `$6$ percent` below". */
  MedianPercentBelow: (ratios: readonly number[]) =>
    `$${distances([logPercent(median(ratios))], -1)[0].toFixed(0)}$ percent`,
  /** The distance of a median that is above 1: "a median `$5$ percent` above". */
  MedianPercentAbove: (ratios: readonly number[]) =>
    `$${distances([logPercent(median(ratios))], 1)[0].toFixed(0)}$ percent`
} satisfies Record<string, (ratios: readonly number[]) => string>

/** One metric per set of `sets` and form of `PERCENT_FORMS`, named `<set><form>`. */
export function percentMetrics<T>(
  sets: Readonly<Record<string, RatioSet<T>>>
): Readonly<Record<string, (data: T) => string>> {
  return Object.fromEntries(
    Object.entries(sets).flatMap(([name, set]) =>
      Object.entries(PERCENT_FORMS).map(([form, text]) => [
        `${name}${form}`,
        (data: T) => text(set(data))
      ])
    )
  )
}
