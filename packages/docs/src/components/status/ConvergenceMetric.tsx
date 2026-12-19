import MathLabel from '@site/src/components/MathLabel'
import { LEVEL4_HALOS } from '@site/src/components/render/halos'
import { CONVERGENCE_METRICS } from '@site/src/components/status/convergence'
import { type MetricName, STATUS_METRICS } from '@site/src/components/status/statusMetrics'
import useStatusData from '@site/src/components/status/useStatusData'
import React, { type ReactNode } from 'react'

/** A number that compares the halos of the analysis at Level 4 and at Level 3. */
export type ConvergenceMetricName = keyof typeof CONVERGENCE_METRICS

/** The value of a metric once its records have loaded, or the error that stopped them. */
function Value({
  label,
  error
}: {
  readonly label: string | null
  readonly error: string | null
}): ReactNode {
  if (error !== null) {
    return <span className="metric metric--error">(no data: {error})</span>
  }
  return (
    <span className="metric">{label === null ? '(loading)' : <MathLabel label={label} />}</span>
  )
}

/**
 * A number of the status pages computed from the records of the same halos at Level 4, the
 * standard resolution of the Auriga release, for the comparison of the two levels.
 */
export function Level4Metric({ name }: { readonly name: MetricName }): ReactNode {
  const { value, error } = useStatusData(LEVEL4_HALOS)
  return <Value label={value === null ? null : STATUS_METRICS[name](value)} error={error} />
}

/** A number that compares the records of the two levels (`convergence.ts`). */
export function ConvergenceMetric({ name }: { readonly name: ConvergenceMetricName }): ReactNode {
  const fine = useStatusData()
  const coarse = useStatusData(LEVEL4_HALOS)
  const error = fine.error ?? coarse.error
  const label =
    fine.value === null || coarse.value === null
      ? null
      : CONVERGENCE_METRICS[name]({ coarse: coarse.value, fine: fine.value })
  return <Value label={label} error={error} />
}
