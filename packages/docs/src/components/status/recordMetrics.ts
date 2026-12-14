/**
 * The numbers of the Milky Way page and of the page across galaxies that their records give,
 * as inline math. They are plain functions of the records, so that the pages and the paper
 * (`scripts/paper-numbers.ts`) quote the same numbers.
 */

import {
  between,
  count,
  fixed,
  percent,
  percentUpTo,
  plusMinus,
  signed,
  upTo
} from '@site/src/components/status/format'
import {
  type JrRelationData,
  type LeftOut,
  type Line
} from '@site/src/components/status/jrRelation'
import {
  agrees,
  andList,
  extent,
  median,
  trendText,
  trendValueText
} from '@site/src/components/status/metrics'
import {
  boxText,
  type CellRatio,
  cellMedian,
  type ImigBin,
  type ImigCell,
  type ImigCells,
  type ImigHeight,
  imigAge,
  isMeasured,
  measuredIn,
  type FamilyMember,
  type Inversion,
  type MilkyWayData,
  type MwBin,
  type MwRange,
  type MwSurvey,
  type TargetedCells,
  tracerGrowth
} from '@site/src/components/status/milkyWay'
import type { MwChecks } from '@site/src/components/status/mwChecks'
import type { RatioSet } from '@site/src/components/status/percentMetrics'
import type { Estimate, Trend } from '@site/src/components/status/record'
import * as d3 from 'd3'

/** The halo whose removal moves the slope with the self-consistent heights the most. */
function mostInfluential(d: JrRelationData): LeftOut {
  const shift = (left: LeftOut) => Math.abs(left.lines.lineScaled.slope - d.lineScaled.slope)
  return d.leaveOneOut.reduce((best, left) => (shift(left) > shift(best) ? left : best))
}

/** The slope of a line with its error and its unit, km/s, inside the math so that the paper and the pages agree. */
function lineText(line: Line): string {
  return `\${${line.slope.toFixed(0)} \\pm ${line.slopeErr.toFixed(0)}}\\,\\mathrm{km\\,s^{-1}}$`
}

/** The growth of a height with sigma_z, h_Z proportional to sigma_z^slope, with its error. */
function dispersionText(slope: Trend): string {
  return `$\\sigma_z^{${slope.value.toFixed(2)} \\pm ${slope.err.toFixed(2)}}$`
}

/** The midplane density of McKee et al. (2015, their Eq. 57), Msun/pc^3, which the family is tested against. */
const MCKEE_RHO0 = { value: 0.097, err: 0.013 } as const

/** The slope of the least-squares line of ln `y` against ln `x`. */
function logSlope(x: readonly number[], y: readonly number[]): number {
  const lx = x.map(Math.log)
  const ly = y.map(Math.log)
  const mx = d3.mean(lx) ?? Number.NaN
  const my = d3.mean(ly) ?? Number.NaN
  const sxy = d3.sum(lx, (v, i) => (v - mx) * (ly[i] - my))
  const sxx = d3.sum(lx, (v) => (v - mx) ** 2)
  return sxy / sxx
}

/** The surveys, in the order in which the prose names them: LAMOST, APOGEE on the astroNN and the distmass scale. */
const MW_SURVEYS = ['lamost', 'apogee', 'apogee_distmass'] as const

/** eta with its error, as a fit of the heights against sigma_z gives it. */
function etaText(eta: Trend): string {
  return plusMinus(eta.value, eta.err, 2, false)
}

/** One quantity of the inversion of every survey with its error, in the order of the surveys, joined by commas. */
function inversionText(
  inversions: readonly Inversion[],
  of: (inv: Inversion) => Estimate,
  digits: number
): string {
  return andList(inversions.map((inv) => plusMinus(of(inv).value, of(inv).err, digits, false)))
}

/** The potentials of the family within one error of the measured rho_0 and Sigma_1.1. */
function admissible(data: MilkyWayData): readonly FamilyMember[] {
  return data.family.filter((m) => m.admissible)
}

/** The member of the family without changes, which is McMillan (2017) itself. */
function mcmillan(data: MilkyWayData): FamilyMember {
  const found = data.family.find(
    (m) => m.thinFactor === 1 && m.thinHeight === 0.3 && m.haloFactor === 1
  )
  if (found === undefined) {
    throw new Error('the family has no member without changes')
  }
  return found
}

function survey(data: MilkyWayData, name: string): MwSurvey {
  const found = data.surveys.find((s) => s.name === name)
  if (found === undefined) {
    throw new Error(`no survey ${name}`)
  }
  return found
}

function range(data: MilkyWayData, name: string, lo: number): MwRange {
  const found = survey(data, name).ranges.find((r) => r.lo === lo)
  if (found === undefined) {
    throw new Error(`no range from ${lo} Gyr in ${name}`)
  }
  return found
}

function ratioRange(data: MilkyWayData, name: string, which: 'ratioTracer' | 'ratioSheet'): string {
  return between(extent(survey(data, name).bins.map((b) => b[which].value)))
}

function within10(data: MilkyWayData, name: string): string {
  const ratios = survey(data, name).bins.map((b) => b.ratioTracer.value)
  return `${ratios.filter((r) => agrees(r)).length} of ${ratios.length}`
}

/** The oldest bin of the survey `name`. */
function oldestBin(data: MilkyWayData, name: string): MwBin {
  const bins = survey(data, name).bins
  return bins.reduce((oldest, b) => (b.ageLo > oldest.ageLo ? b : oldest), bins[0])
}

/**
 * The tracer over h_Z of the oldest bin of `name` in each admissible potential, NaN where the
 * tracer is thicker than the counts can measure.
 */
function oldestFamilyRatios(data: MilkyWayData, name: string): readonly number[] {
  const bin = oldestBin(data, name)
  return data.family.flatMap((m, i) => (m.admissible ? [bin.ratioFamily[i]] : []))
}

function countHeight(data: MilkyWayData, name: string, ageLo: number): string {
  const bin = survey(data, name).bins.find((b) => b.ageLo === ageLo)
  return bin === undefined
    ? 'none'
    : `${plusMinus(bin.measured.value, bin.measured.err, 3, false)} kpc`
}

/** The Imig et al. bins whose mean age lies in [lo, hi) Gyr. */
function imigBins(data: MilkyWayData, lo = 0, hi = Number.POSITIVE_INFINITY): readonly ImigBin[] {
  return data.imig.bins.filter((b) => imigAge(b) >= lo && imigAge(b) < hi)
}

/** The range of the height `top` over the height `bottom` in the Imig et al. bins of mean age in [lo, hi) Gyr. */
function heightRatios(
  data: MilkyWayData,
  top: ImigHeight,
  bottom: ImigHeight,
  lo?: number,
  hi?: number
): string {
  return between(
    extent(imigBins(data, lo, hi).map((b) => b.heights[top].value / b.heights[bottom].value))
  )
}

/** The range of the tracer over the height `height` in the Imig et al. bins. */
function imigRatios(data: MilkyWayData, height: ImigHeight): string {
  return between(extent(data.imig.bins.map((b) => b.ratios[height].value)))
}

/** The Imig et al. bin that holds `age` Gyr, if any. */
function imigBinAt(data: MilkyWayData, age: number): ImigBin | undefined {
  return data.imig.bins.find((b) => b.ageLo <= age && age < b.ageHi)
}

/** The height `height` of the Imig et al. bin that holds `age` Gyr. */
function imigHeight(data: MilkyWayData, height: ImigHeight, age: number): string {
  const bin = imigBinAt(data, age)
  return bin === undefined
    ? 'none'
    : `${plusMinus(bin.heights[height].value, bin.heights[height].err, 3, false)} kpc`
}

/** The median of the ratio `ratio` in the measured `cells` whose [M/H] center lies in [lo, hi), and their number. */
function medianText(
  cells: ImigCells,
  lo: number,
  hi: number,
  ratio: CellRatio = 'counted'
): string {
  const { median, n } = cellMedian(cells, lo, hi, ratio)
  return `${fixed(median)} over ${n} cells`
}

/** The median of the ratio `ratio` in the measured APOGEE cells whose age bin lies inside [lo, hi) Gyr, and their number. */
function ageMedianText(data: MilkyWayData, ratio: CellRatio, lo: number, hi: number): string {
  const values = data.imigCells.cells
    .filter((c) => isMeasured(data.imigCells, c) && c.ageLo >= lo - 1e-9 && c.ageHi <= hi + 1e-9)
    .map((c) => c.ratios[ratio].value)
    .filter((r) => Number.isFinite(r))
  return `${fixed(median(values))} over ${values.length} cells`
}

/** The median gradient of our counts over the measured APOGEE cells whose [M/H] center lies in [lo, hi), per kpc. */
function gradientText(data: MilkyWayData, lo: number, hi: number): string {
  return `${signed(median(measuredIn(data.imigCells, lo, hi).map((c) => c.ours.gradient)))} kpc$^{-1}$`
}

/** What the counts of the survey `name` give an exponential of `scale` kpc, over the scale. */
function biasText(data: MilkyWayData, name: string, scale: number): string {
  const { scales, ratios } = survey(data, name).bias
  return fixed(ratios[scales.findIndex((s) => Math.abs(s - scale) < 1e-9)] ?? Number.NaN)
}

/** The range over the measured APOGEE cells of `value`, with three decimals. */
function cellRange(data: MilkyWayData, value: (cell: ImigCell) => number): string {
  const cells = data.imigCells.cells.filter((c) => isMeasured(data.imigCells, c))
  return between(extent(cells.map(value)), 3)
}

/** The median shape of the measured APOGEE cells with [M/H] in [lo, hi), slice by slice. */
function medianShape(data: MilkyWayData, lo: number, hi: number): readonly number[] {
  const shapes = measuredIn(data.imigCells, lo, hi).map((c) => c.ours.shape)
  return data.sliceEdges
    .slice(1)
    .map((_, i) => median(shapes.map((shape) => shape[i] ?? Number.NaN)))
}

/** The targeting box `index` of the record and its cells. */
function targeted(data: MilkyWayData, index: number): TargetedCells {
  const found = data.imigCellsTargeting[index]
  if (found === undefined) {
    throw new Error(`no targeting box ${index}`)
  }
  return found
}

/** One number per survey and per potential that matches the measured densities: `of` the bins of the survey in it. */
function admissibleMedians(
  d: MilkyWayData,
  of: (bin: MwBin, member: number) => number
): readonly number[] {
  return d.family.flatMap((m, i) =>
    m.admissible ? MW_SURVEYS.map((name) => median(survey(d, name).bins.map((b) => of(b, i)))) : []
  )
}

/** The ratios of the tracer to the counted h_Z of the bins of the survey `name`. */
function tracerRatios(d: MilkyWayData, name: string): readonly number[] {
  return survey(d, name).bins.map((b) => b.ratioTracer.value)
}

/**
 * The ratios of heights of the Milky Way that the paper quotes as percentages
 * (`percentMetrics.ts`): a predicted over a counted height, unless the name says otherwise.
 */
export const MW_RATIO_SETS = {
  lamostTracer: (d: MilkyWayData) => tracerRatios(d, 'lamost'),
  apogeeTracer: (d: MilkyWayData) => tracerRatios(d, 'apogee'),
  distmassTracer: (d: MilkyWayData) => tracerRatios(d, 'apogee_distmass'),
  // The median of each survey, in the potential of McMillan (2017).
  mwTracerMedians: (d: MilkyWayData) => MW_SURVEYS.map((name) => median(tracerRatios(d, name))),
  familyTracerMedians: (d: MilkyWayData) => admissibleMedians(d, (b, i) => b.ratioFamily[i]),
  coevalMedians: (d: MilkyWayData) =>
    MW_SURVEYS.map((name) => median(survey(d, name).bins.map((b) => b.ratioCoeval))),
  familyCoevalMedians: (d: MilkyWayData) => admissibleMedians(d, (b, i) => b.ratioFamilyCoeval[i]),
  familyOldestAstroNN: (d: MilkyWayData) => oldestFamilyRatios(d, 'apogee'),
  mwJeans: (d: MilkyWayData) =>
    MW_SURVEYS.flatMap((name) => survey(d, name).bins.map((b) => b.ratioJeans.value)),
  mwJeansMedians: (d: MilkyWayData) =>
    MW_SURVEYS.map((name) => median(survey(d, name).bins.map((b) => b.ratioJeans.value))),
  // The Jeans height with the measured sigma_z(z) over the tracer.
  jeansOverTracer: (d: MilkyWayData) =>
    MW_SURVEYS.flatMap((name) => survey(d, name).bins.map((b) => b.jeans / b.tracer)),
  // Our exponential fit to the counts over the model of Imig et al. (2025), cell by cell.
  cellsExp: (d: MilkyWayData) => [
    cellMedian(d.imigCells, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, 'exponential')
      .median
  ],
  // The exponential fit to the whole profile of the tracer over the fit below 1.2 kpc.
  estimatorWhole: (d: MilkyWayData) => d.estimators.map((e) => e.exponentialWhole / e.exponential)
} satisfies Record<string, RatioSet<MilkyWayData>>

export const MW_METRICS = {
  r0: (d: MilkyWayData) => fixed(d.r0, 3),
  sigmaSurf: (d: MilkyWayData) => fixed(d.sigmaSurf, 1),
  nBootstrap: (d: MilkyWayData) => String(d.nBootstrap),
  lamostGaia: (d: MilkyWayData) => count(survey(d, 'lamost').nGaia),
  lamostMatched: (d: MilkyWayData) => count(survey(d, 'lamost').nMatched),
  apogeeGaia: (d: MilkyWayData) => count(survey(d, 'apogee').nGaia),
  apogeeMatched: (d: MilkyWayData) => count(survey(d, 'apogee').nMatched),
  distmassMatched: (d: MilkyWayData) => count(survey(d, 'apogee_distmass').nMatched),
  lamostTracer: (d: MilkyWayData) => ratioRange(d, 'lamost', 'ratioTracer'),
  mwSheetRange: (d: MilkyWayData) =>
    between(
      extent(MW_SURVEYS.flatMap((name) => survey(d, name).bins.map((b) => b.ratioSheet.value)))
    ),
  mwSheetTrends0: (d: MilkyWayData) =>
    andList(MW_SURVEYS.map((name) => trendText(range(d, name, 0).sheet))),
  jeansRatios: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.mwJeans(d))),
  jeansMedians: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.mwJeansMedians(d))),
  jeansBelowOne: (d: MilkyWayData) => {
    const ratios = MW_SURVEYS.flatMap((name) => survey(d, name).bins.map((b) => b.ratioJeans.value))
    return `${ratios.filter((r) => r < 1).length} of ${ratios.length}`
  },
  jeansTrends0: (d: MilkyWayData) =>
    andList(MW_SURVEYS.map((name) => trendText(range(d, name, 0).jeans))),
  familyAdmissible: (d: MilkyWayData) =>
    `${d.family.filter((m) => m.admissible).length} of ${d.family.length}`,
  familyRho0: (d: MilkyWayData) => between(extent(admissible(d).map((m) => m.rho0)), 3),
  familySigma11: (d: MilkyWayData) => between(extent(admissible(d).map((m) => m.sigma11)), 1),
  familyVCirc: (d: MilkyWayData) => between(extent(admissible(d).map((m) => m.vCirc)), 0),
  mcmillanRho0: (d: MilkyWayData) => fixed(mcmillan(d).rho0, 3),
  mcmillanSigma11: (d: MilkyWayData) => fixed(mcmillan(d).sigma11, 1),
  mcmillanVCirc: (d: MilkyWayData) => fixed(mcmillan(d).vCirc, 0),
  familyTracerMedians: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.familyTracerMedians(d))),
  familyOldestMissing: (d: MilkyWayData) =>
    andList(
      ['apogee', 'apogee_distmass'].map((name) =>
        String(oldestFamilyRatios(d, name).filter((r) => !Number.isFinite(r)).length)
      )
    ),
  familyOldestAstroNN: (d: MilkyWayData) => between(extent(oldestFamilyRatios(d, 'apogee'))),
  familyOldestAstroNNSigmas: (d: MilkyWayData) => {
    const tracer = oldestBin(d, 'apogee').ratioTracer
    return between(
      extent(oldestFamilyRatios(d, 'apogee').map((r) => Math.log(r) / (tracer.err / tracer.value))),
      1
    )
  },
  coevalOldestMissing: (d: MilkyWayData) => {
    const missing = MW_SURVEYS.map((name) => {
      const bin = oldestBin(d, name)
      return d.family.filter((m, i) => m.admissible && !Number.isFinite(bin.ratioFamilyCoeval[i]))
        .length
    })
    return andList(missing.map(String))
  },
  familyGrowthWindow: (d: MilkyWayData) =>
    between(extent(admissible(d).map((m) => m.growthWindow))),
  familyGrowthWhole: (d: MilkyWayData) => between(extent(admissible(d).map((m) => m.growthWhole))),
  coevalMedians: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.coevalMedians(d))),
  familyCoevalMedians: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.familyCoevalMedians(d))),
  bIsoMw: (d: MilkyWayData) =>
    between(extent(MW_SURVEYS.flatMap((name) => survey(d, name).bins.map((b) => b.bIsothermal)))),
  inversionRho0: (d: MilkyWayData) => inversionText(d.inversions, (inv) => inv.rho0, 3),
  inversionSigma11: (d: MilkyWayData) => inversionText(d.inversions, (inv) => inv.sigma11, 0),
  inversionBins: (d: MilkyWayData) => andList(d.inversions.map((inv) => String(inv.nBins))),
  inversionCoevalBins: (d: MilkyWayData) =>
    andList(d.inversionsCoeval.map((inv) => String(inv.nBins))),
  inversionCorrelation: (d: MilkyWayData) =>
    between(extent(d.inversions.map((inv) => inv.correlation))),
  familySigma11All: (d: MilkyWayData) => between(extent(d.family.map((m) => m.sigma11)), 0),
  inversionCoevalSigmas: (d: MilkyWayData) =>
    andList(
      d.inversionsCoeval.map((inv) =>
        fixed((inv.rho0.value - MCKEE_RHO0.value) / Math.hypot(inv.rho0.err, MCKEE_RHO0.err), 1)
      )
    ),
  mwTracerEta: (d: MilkyWayData) =>
    between(
      extent(
        MW_SURVEYS.map((name) => {
          const bins = survey(d, name).bins
          return logSlope(
            bins.map((b) => b.sigmaZ.value),
            bins.map((b) => b.tracer)
          )
        })
      )
    ),
  jeansOverTracer: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.jeansOverTracer(d))),
  jeansBelowTracer: (d: MilkyWayData) => {
    const ratios = MW_SURVEYS.flatMap((name) => survey(d, name).bins.map((b) => b.jeans / b.tracer))
    return `${ratios.filter((r) => r < 1).length} of ${ratios.length}`
  },
  inversionChi2: (d: MilkyWayData) => between(extent(d.inversions.map((inv) => inv.chi2Dof)), 1),
  inversionModelRms: (d: MilkyWayData) =>
    percentUpTo(Math.max(...d.inversions.map((inv) => inv.modelRms)), 1),
  inversionCoevalRho0: (d: MilkyWayData) => inversionText(d.inversionsCoeval, (inv) => inv.rho0, 3),
  inversionCoevalSigma11: (d: MilkyWayData) =>
    inversionText(d.inversionsCoeval, (inv) => inv.sigma11, 0),
  inversionCoevalChi2: (d: MilkyWayData) =>
    between(extent(d.inversionsCoeval.map((inv) => inv.chi2Dof)), 1),
  mwBetaZ: (d: MilkyWayData) =>
    between(extent(MW_SURVEYS.map((name) => range(d, name, 0).betaZ.value))),
  mwBetaH: (d: MilkyWayData) =>
    between(extent(MW_SURVEYS.map((name) => range(d, name, 0).betaH.value))),
  mwEtaBetaZ: (d: MilkyWayData) =>
    between(
      extent(
        MW_SURVEYS.map((name) => {
          const r = range(d, name, 0)
          return r.eta.value * r.betaZ.value
        })
      )
    ),
  mwTwoBetaZ: (d: MilkyWayData) =>
    between(extent(MW_SURVEYS.map((name) => 2 * range(d, name, 0).betaZ.value))),
  tracerMedians: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.mwTracerMedians(d))),
  tracerBelowOne: (d: MilkyWayData) => {
    const ratios = MW_SURVEYS.flatMap((name) =>
      survey(d, name).bins.map((b) => b.ratioTracer.value)
    )
    return `${ratios.filter((r) => r < 1).length} of ${ratios.length}`
  },
  apogeeTracer: (d: MilkyWayData) => ratioRange(d, 'apogee', 'ratioTracer'),
  distmassTracer: (d: MilkyWayData) => ratioRange(d, 'apogee_distmass', 'ratioTracer'),
  lamostTracerTrend0: (d: MilkyWayData) => trendText(range(d, 'lamost', 0).tracer),
  apogeeTracerTrend0: (d: MilkyWayData) => trendText(range(d, 'apogee', 0).tracer),
  lamostTracerTrend2: (d: MilkyWayData) => trendText(range(d, 'lamost', 2).tracer),
  apogeeTracerTrend2: (d: MilkyWayData) => trendText(range(d, 'apogee', 2).tracer),
  distmassTracerTrend0: (d: MilkyWayData) => trendText(range(d, 'apogee_distmass', 0).tracer),
  distmassTracerTrend2: (d: MilkyWayData) => trendText(range(d, 'apogee_distmass', 2).tracer),
  lamostTracerTrendValue0: (d: MilkyWayData) => trendValueText(range(d, 'lamost', 0).tracer),
  apogeeTracerTrendValue0: (d: MilkyWayData) => trendValueText(range(d, 'apogee', 0).tracer),
  distmassTracerTrendValue0: (d: MilkyWayData) =>
    trendValueText(range(d, 'apogee_distmass', 0).tracer),
  lamostTracerTrendValue2: (d: MilkyWayData) => trendValueText(range(d, 'lamost', 2).tracer),
  apogeeTracerTrendValue2: (d: MilkyWayData) => trendValueText(range(d, 'apogee', 2).tracer),
  distmassTracerTrendValue2: (d: MilkyWayData) =>
    trendValueText(range(d, 'apogee_distmass', 2).tracer),
  lamostSheetTrendValue0: (d: MilkyWayData) => trendValueText(range(d, 'lamost', 0).sheet),
  apogeeSheetTrendValue0: (d: MilkyWayData) => trendValueText(range(d, 'apogee', 0).sheet),
  distmassSheetTrendValue0: (d: MilkyWayData) =>
    trendValueText(range(d, 'apogee_distmass', 0).sheet),
  lamostEta: (d: MilkyWayData) => etaText(range(d, 'lamost', 0).eta),
  apogeeEta: (d: MilkyWayData) => etaText(range(d, 'apogee', 0).eta),
  distmassEta: (d: MilkyWayData) => etaText(range(d, 'apogee_distmass', 0).eta),
  lamostWithin10: (d: MilkyWayData) => within10(d, 'lamost'),
  apogeeWithin10: (d: MilkyWayData) => within10(d, 'apogee'),
  distmassWithin10: (d: MilkyWayData) => within10(d, 'apogee_distmass'),
  apogeeHz24: (d: MilkyWayData) => countHeight(d, 'apogee', 2),
  distmassFailed810: (d: MilkyWayData) => {
    const bin = survey(d, 'apogee_distmass').bins.find((b) => b.ageLo === 8)
    return bin === undefined ? 'none' : percent(bin.failed, 0)
  },
  distmassHz24: (d: MilkyWayData) => countHeight(d, 'apogee_distmass', 2),
  imigAges7: (d: MilkyWayData) => {
    const bin = imigBinAt(d, 7)
    return bin === undefined ? 'none' : `${fixed(bin.ageLo)}-${fixed(bin.ageHi)} Gyr`
  },
  imigHz7: (d: MilkyWayData) => imigHeight(d, 'imigMass', 7),
  imigCountsHz7: (d: MilkyWayData) => imigHeight(d, 'imigCounts', 7),
  countsDistmassHz7: (d: MilkyWayData) => imigHeight(d, 'countsDistmass', 7),
  imigWeighting: (d: MilkyWayData) => heightRatios(d, 'imigCounts', 'imigMass'),
  imigAgeScale: (d: MilkyWayData) => heightRatios(d, 'countsAstronn', 'countsDistmass'),
  imigGapYoung: (d: MilkyWayData) => heightRatios(d, 'countsDistmass', 'imigCounts', 0, 4),
  imigGapOld: (d: MilkyWayData) => heightRatios(d, 'countsDistmass', 'imigCounts', 4),
  imigMassRatio: (d: MilkyWayData) => imigRatios(d, 'imigMass'),
  imigCountsRatio: (d: MilkyWayData) => imigRatios(d, 'imigCounts'),
  countsDistmassRatio: (d: MilkyWayData) => imigRatios(d, 'countsDistmass'),
  imigMassTrend: (d: MilkyWayData) => trendText(d.imig.trends.imigMass),
  imigCountsTrend: (d: MilkyWayData) => trendText(d.imig.trends.imigCounts),
  countsDistmassTrend: (d: MilkyWayData) => trendText(d.imig.trends.countsDistmass),
  cellsMin: (d: MilkyWayData) => String(d.imigCells.minMatches),
  cellsMeasured: (d: MilkyWayData) => `${d.imigCells.nMeasured} of ${d.imigCells.cells.length}`,
  cellsMedian: (d: MilkyWayData) => fixed(d.imigCells.medianRatio),
  cellsTrend: (d: MilkyWayData) => trendText(d.imigCells.trends.counted.metallicity),
  cellsTrendAge: (d: MilkyWayData) => trendText(d.imigCells.trends.counted.age),
  cellsExpMedian: (d: MilkyWayData) =>
    medianText(d.imigCells, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, 'exponential'),
  cellsExpPoor: (d: MilkyWayData) =>
    medianText(d.imigCells, Number.NEGATIVE_INFINITY, -0.1, 'exponential'),
  cellsExpSolar: (d: MilkyWayData) => medianText(d.imigCells, -0.1, 0.1, 'exponential'),
  cellsExpRich: (d: MilkyWayData) =>
    medianText(d.imigCells, 0.1, Number.POSITIVE_INFINITY, 'exponential'),
  cellsExpTrend: (d: MilkyWayData) => trendText(d.imigCells.trends.exponential.metallicity),
  cellsExpTrendAge: (d: MilkyWayData) => trendText(d.imigCells.trends.exponential.age),
  cellsExpYoung: (d: MilkyWayData) => ageMedianText(d, 'exponential', 0, 2.51),
  cellsExpOld: (d: MilkyWayData) => ageMedianText(d, 'exponential', 5.01, Number.POSITIVE_INFINITY),
  cellsTracerPoor: (d: MilkyWayData) =>
    medianText(d.imigCells, Number.NEGATIVE_INFINITY, -0.1, 'tracer'),
  cellsTracerSolar: (d: MilkyWayData) => medianText(d.imigCells, -0.1, 0.1, 'tracer'),
  cellsTracerRich: (d: MilkyWayData) =>
    medianText(d.imigCells, 0.1, Number.POSITIVE_INFINITY, 'tracer'),
  cellsTracerTrend: (d: MilkyWayData) => trendText(d.imigCells.trends.tracer.metallicity),
  cellsTracerTrendAge: (d: MilkyWayData) => trendText(d.imigCells.trends.tracer.age),
  cellsKinMin: (d: MilkyWayData) =>
    String(
      Math.min(
        ...d.imigCells.cells
          .filter((c) => isMeasured(d.imigCells, c) && Number.isFinite(c.ratios.tracer.value))
          .map((c) => c.kinematics.nKin)
      )
    ),
  cellsWithTracer: (d: MilkyWayData) => {
    const measured = d.imigCells.cells.filter((c) => isMeasured(d.imigCells, c))
    return `${measured.filter((c) => Number.isFinite(c.ratios.tracer.value)).length} of ${measured.length}`
  },
  gradientPoor: (d: MilkyWayData) => gradientText(d, Number.NEGATIVE_INFINITY, -0.1),
  gradientRich: (d: MilkyWayData) => gradientText(d, 0.1, Number.POSITIVE_INFINITY),
  lamostExpTrendAge: (d: MilkyWayData) => trendText(d.imigCellsLamost.trends.exponential.age),
  cellsMetalPoor: (d: MilkyWayData) => medianText(d.imigCells, Number.NEGATIVE_INFINITY, -0.1),
  cellsMetalSolar: (d: MilkyWayData) => medianText(d.imigCells, -0.1, 0.1),
  cellsMetalRich: (d: MilkyWayData) => medianText(d.imigCells, 0.1, Number.POSITIVE_INFINITY),
  cellsMatches: (d: MilkyWayData) => count(d.imigCells.nMatches),
  boxA: (d: MilkyWayData) => boxText(targeted(d, 0).box),
  boxB: (d: MilkyWayData) => boxText(targeted(d, 1).box),
  boxMatchesA: (d: MilkyWayData) => count(targeted(d, 0).cells.nMatches),
  boxMatchesB: (d: MilkyWayData) => count(targeted(d, 1).cells.nMatches),
  boxPoorA: (d: MilkyWayData) => medianText(targeted(d, 0).cells, Number.NEGATIVE_INFINITY, -0.1),
  boxPoorB: (d: MilkyWayData) => medianText(targeted(d, 1).cells, Number.NEGATIVE_INFINITY, -0.1),
  boxRichA: (d: MilkyWayData) => medianText(targeted(d, 0).cells, 0.1, Number.POSITIVE_INFINITY),
  boxRichB: (d: MilkyWayData) => medianText(targeted(d, 1).cells, 0.1, Number.POSITIVE_INFINITY),
  boxTrendA: (d: MilkyWayData) => trendText(targeted(d, 0).cells.trends.counted.metallicity),
  boxTrendB: (d: MilkyWayData) => trendText(targeted(d, 1).cells.trends.counted.metallicity),
  slopeCountsApogee: (d: MilkyWayData) => trendText(d.imigCells.slopes.counts),
  slopeExpApogee: (d: MilkyWayData) => trendText(d.imigCells.slopes.countsExponential),
  slopeSunApogee: (d: MilkyWayData) => trendText(d.imigCells.slopes.imigSun),
  slopeTracerApogee: (d: MilkyWayData) => trendText(d.imigCells.slopes.tracer),
  slopeSigmaApogee: (d: MilkyWayData) => trendText(d.imigCells.slopes.sigmaZ),
  slopeCountsLamost: (d: MilkyWayData) => trendText(d.imigCellsLamost.slopes.counts),
  slopeExpLamost: (d: MilkyWayData) => trendText(d.imigCellsLamost.slopes.countsExponential),
  slopeSunLamost: (d: MilkyWayData) => trendText(d.imigCellsLamost.slopes.imigSun),
  slopeTracerLamost: (d: MilkyWayData) => trendText(d.imigCellsLamost.slopes.tracer),
  estimatorRatios: (d: MilkyWayData) =>
    between(extent(d.estimators.map((e) => e.windowed / e.exponential))),
  estimatorSigmas: (d: MilkyWayData) => between(extent(d.estimators.map((e) => e.sigmaZ)), 0),
  dispersionCounts: (d: MilkyWayData) => dispersionText(d.imigCells.dispersion.countsExponential),
  dispersionImig: (d: MilkyWayData) => dispersionText(d.imigCells.dispersion.imigExponential),
  countsBelowTracerGrowth: (d: MilkyWayData) => {
    const counts = d.imigCells.dispersion.countsExponential
    return between(
      extent(admissible(d).map((m) => (m.growthWindow - counts.value) / counts.err)),
      1
    )
  },
  dispersionSun: (d: MilkyWayData) => dispersionText(d.imigCells.dispersion.imigSun),
  tracerGrowth: (d: MilkyWayData) => `$\\sigma_z^{${tracerGrowth(d.estimators).slope.toFixed(2)}}$`,
  estimatorWhole: (d: MilkyWayData) => between(extent(MW_RATIO_SETS.estimatorWhole(d))),
  gradientRange: (d: MilkyWayData) =>
    between(extent(d.surveys.flatMap((s) => s.bins.map((b) => b.gradient)))),
  distmassTracerOld: (d: MilkyWayData) =>
    between(
      extent(
        survey(d, 'apogee_distmass')
          .bins.filter((b) => b.ageLo >= 4)
          .map((b) => b.ratioTracer.value)
      )
    ),
  biasApogee15: (d: MilkyWayData) => biasText(d, 'apogee', 0.15),
  biasApogee20: (d: MilkyWayData) => biasText(d, 'apogee', 0.2),
  biasApogee40: (d: MilkyWayData) => biasText(d, 'apogee', 0.4),
  modelGeometry: (d: MilkyWayData) => cellRange(d, (c) => c.theirs.window / c.theirs.sun.value),
  modelSlices: (d: MilkyWayData) => cellRange(d, (c) => c.theirs.counted.value / c.theirs.window),
  theirExponential: (d: MilkyWayData) =>
    cellRange(d, (c) => c.theirs.exponential.value / c.theirs.sun.value),
  shapePoorMidplane: (d: MilkyWayData) =>
    fixed(medianShape(d, Number.NEGATIVE_INFINITY, -0.1)[0] ?? Number.NaN),
  shapeRichMidplane: (d: MilkyWayData) =>
    fixed(medianShape(d, 0.1, Number.POSITIVE_INFINITY)[0] ?? Number.NaN),
  shapeRichPeak: (d: MilkyWayData) =>
    fixed(Math.max(...medianShape(d, 0.1, Number.POSITIVE_INFINITY))),
  lamostCells: (d: MilkyWayData) => String(d.imigCellsLamost.nMeasured),
  lamostCellMatches: (d: MilkyWayData) => count(d.imigCellsLamost.nMatches),
  cellsStars: (d: MilkyWayData) => {
    const measured = d.imigCells.cells.filter((c) => isMeasured(d.imigCells, c))
    const sum = (cells: readonly { readonly nStars: number }[]) =>
      cells.reduce((total, c) => total + c.nStars, 0)
    return `${count(sum(measured))} of their ${count(sum(d.imigCells.cells))} stars`
  }
} satisfies Record<string, (d: MilkyWayData) => string>

export const JR_METRICS = {
  slopePalicio: (d: JrRelationData) => lineText(d.linePalicio),
  slopeScaled: (d: JrRelationData) => lineText(d.lineScaled),
  palicioSlope: (d: JrRelationData) => fixed(d.palicioSlope, 1),
  jrRange: (d: JrRelationData) => between(extent(d.points.map((p) => p.jrW)), 1),
  hzPalicioRange: (d: JrRelationData) => between(extent(d.points.map((p) => p.hzPalicio))),
  hzScaledRange: (d: JrRelationData) => between(extent(d.points.map((p) => p.hzScaled))),
  largestShifts: (d: JrRelationData) =>
    [...d.points]
      .sort((a, b) => b.hzPalicio / b.hzScaled - a.hzPalicio / a.hzScaled)
      .slice(0, 2)
      .map((p) => `${p.halo} (${fixed(p.hzPalicio / p.hzScaled)})`)
      .join(' and '),
  scaledDeviation: (d: JrRelationData) =>
    fixed(Math.abs(d.lineScaled.slope - d.palicioSlope) / d.lineScaled.slopeErr, 1),
  palicioDeviation: (d: JrRelationData) =>
    fixed(Math.abs(d.linePalicio.slope - d.palicioSlope) / d.linePalicio.slopeErr, 1),
  slopePalicioMixture: (d: JrRelationData) => lineText(d.linePalicioMixture),
  slopeScaledMixture: (d: JrRelationData) => lineText(d.lineScaledMixture),
  scaledMixtureShift: (d: JrRelationData) =>
    fixed(Math.abs(d.lineScaledMixture.slope - d.lineScaled.slope) / d.lineScaled.slopeErr, 1),
  scaledMixtureDeviation: (d: JrRelationData) =>
    fixed(Math.abs(d.lineScaledMixture.slope - d.palicioSlope) / d.lineScaledMixture.slopeErr, 1),
  palicioIntercept: (d: JrRelationData) => fixed(d.palicioIntercept, 1),
  leaveOneOutRange: (d: JrRelationData) =>
    between(extent(d.leaveOneOut.map((left) => left.lines.lineScaled.slope)), 0),
  influentialHalo: (d: JrRelationData) => mostInfluential(d).halo,
  influentialJr: (d: JrRelationData) => {
    const halo = mostInfluential(d).halo
    return fixed(d.points.find((p) => p.halo === halo)?.jrW ?? Number.NaN, 1)
  },
  otherJrMax: (d: JrRelationData) => {
    const halo = mostInfluential(d).halo
    return fixed(Math.max(...d.points.filter((p) => p.halo !== halo).map((p) => p.jrW)), 1)
  },
  withoutInfluentialScaled: (d: JrRelationData) => lineText(mostInfluential(d).lines.lineScaled),
  withoutInfluentialMixture: (d: JrRelationData) =>
    lineText(mostInfluential(d).lines.lineScaledMixture),
  leaveOneOutMixtureShift: (d: JrRelationData) =>
    fixed(
      Math.max(
        ...d.leaveOneOut.map(
          ({ lines }) =>
            Math.abs(lines.lineScaledMixture.slope - lines.lineScaled.slope) /
            lines.lineScaled.slopeErr
        )
      ),
      1
    )
} satisfies Record<string, (d: JrRelationData) => string>

/** The range of *survey* that starts at `lo` Gyr. */
function surveyRange(survey: MwSurvey, lo: number): MwRange {
  const found = survey.ranges.find((r) => r.lo === lo)
  if (found === undefined) {
    throw new Error(`no range from ${lo} Gyr in ${survey.name}`)
  }
  return found
}

/** Every survey of every realization of the ages drawn again. */
function redrawn(d: MwChecks): readonly MwSurvey[] {
  return d.ageErrors.flat()
}

/** h_Z of the bright over the faint half of the tracers in every bin, and its distance from 1 in errors. */
function magnitudeRatios(
  d: MwChecks,
  keep: (survey: string) => boolean = () => true
): readonly { readonly ratio: number; readonly sigmas: number }[] {
  return d.magnitude
    .filter((split) => keep(split.survey))
    .flatMap((split) =>
      split.bright.bins.flatMap((b, i) => {
        const f = split.faint.bins[i]
        const ratio = b.measured.value / f.measured.value
        const sigmas =
          Math.abs(b.measured.value - f.measured.value) / Math.hypot(b.measured.err, f.measured.err)
        return Number.isFinite(ratio) && Number.isFinite(sigmas) ? [{ ratio, sigmas }] : []
      })
    )
}

/** The ratios of heights of the checks of the Milky Way sample that the paper quotes as percentages. */
export const CHECK_RATIO_SETS = {
  // The median of the tracer over the counts of each survey, with the ages drawn again.
  ageTracerMedians: (d: MwChecks) =>
    redrawn(d).map((s) => median(s.bins.map((b) => b.ratioTracer.value))),
  // h_Z of the bright over the faint half of the matches of each bin.
  magnitude: (d: MwChecks) => magnitudeRatios(d).map((r) => r.ratio)
} satisfies Record<string, RatioSet<MwChecks>>

export const CHECK_METRICS = {
  ageRealizations: (d: MwChecks) => String(d.ageErrors.length),
  checkBootstrap: (d: MwChecks) => String(d.nBootstrap),
  ageTracerMedians: (d: MwChecks) => between(extent(CHECK_RATIO_SETS.ageTracerMedians(d))),
  ageTracerTrends0: (d: MwChecks) =>
    between(extent(redrawn(d).map((s) => surveyRange(s, 0).tracer.value)), 3),
  ageTracerTrendMax0: (d: MwChecks) =>
    upTo(
      Math.max(
        ...redrawn(d).map((s) => {
          const t = surveyRange(s, 0).tracer
          return Math.abs(t.value) / t.err
        })
      ),
      1
    ),
  ageEta0: (d: MwChecks) => between(extent(redrawn(d).map((s) => surveyRange(s, 0).eta.value))),
  magnitudeRatioRange: (d: MwChecks) => between(extent(CHECK_RATIO_SETS.magnitude(d))),
  magnitudeWithin2: (d: MwChecks) => {
    const all = magnitudeRatios(d)
    return `${all.filter((r) => r.sigmas <= 2).length} of ${all.length}`
  },
  magnitudeLamostWithin2: (d: MwChecks) => {
    const all = magnitudeRatios(d, (s) => s === 'lamost')
    return `${all.filter((r) => r.sigmas <= 2).length} of ${all.length}`
  },
  magnitudeApogeeWithin2: (d: MwChecks) => {
    const all = magnitudeRatios(d, (s) => s !== 'lamost')
    return `${all.filter((r) => r.sigmas <= 2).length} of ${all.length}`
  },
  magnitudeMaxSigmas: (d: MwChecks) =>
    upTo(Math.max(...magnitudeRatios(d).map((r) => r.sigmas)), 1),
  magnitudeSplits: (d: MwChecks) => between(extent(d.magnitude.map((m) => m.gSplit)), 1)
} satisfies Record<string, (d: MwChecks) => string>
