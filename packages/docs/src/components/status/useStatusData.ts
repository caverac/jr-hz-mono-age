import useBaseUrl from '@docusaurus/useBaseUrl'
import { type Halo, HALOS } from '@site/src/components/render/halos'
import type { Loaded } from '@site/src/components/render/useSampleMeta'
import { loadStatusData, type StatusData } from '@site/src/components/status/data'
import { useEffect, useState } from 'react'

/** One load of the records per page and set of halos, shared by every chart, table and number on it. */
const loads = new Map<string, Promise<StatusData>>()

function load(root: string, halos: readonly Halo[]): Promise<StatusData> {
  const key = `${root}|${halos.map((h) => h.stem).join(',')}`
  const cached = loads.get(key)
  if (cached !== undefined) {
    return cached
  }
  const promise = loadStatusData(root, new AbortController().signal, halos)
  loads.set(key, promise)
  promise.catch(() => loads.delete(key))
  return promise
}

/**
 * The records of `halos` (by default the halos of the analysis, at Level 3) and of the
 * injection test; null until they have loaded.
 */
export default function useStatusData(halos: readonly Halo[] = HALOS): Loaded<StatusData> {
  const root = useBaseUrl('/')
  const [loaded, setLoaded] = useState<Loaded<StatusData>>({ value: null, error: null })
  useEffect(() => {
    let active = true
    load(root, halos)
      .then((value) => {
        if (active) {
          setLoaded({ value, error: null })
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setLoaded({ value: null, error: error instanceof Error ? error.message : String(error) })
        }
      })
    return () => {
      active = false
    }
  }, [root, halos])
  return loaded
}
