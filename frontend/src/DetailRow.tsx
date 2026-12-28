import { useId } from 'react'
import type { Pick } from './api'

type Props = {
  name: string
  values: string[] // eBay's standard values for this detail
  value: string // '' = not answered yet
  onChange: (value: string) => void
  pick?: Pick // what ListRight saw in the photo, if it looked
  similar?: string[] // what the most similar catalog products say
  show?: (v: string) => string
}

/** One detail. Unanswered = a red "Pick one" stamp asking the seller, with ListRight's short list (up to 3) as buttons.
 *  A detail ListRight didn't predict (no pick, e.g. Style) is a plain optional dropdown. */
export function DetailRow({ name, values, value, onChange, pick, similar = [], show = (v) => v }: Props) {
  const id = useId()
  const offered = pick?.options.length ? pick.options : [pick?.guess, pick?.runner_up]
  const candidates = offered.filter((v): v is string => !!v && values.includes(v)).slice(0, 3)

  // ListRight looked but wasn't sure: the seller must pick (red stamp), then it's theirs (green stamp)
  const asked = !!pick && !pick.value

  return (
    <div className={asked && !value ? 'row row-ask' : 'row'}>
      <label className="row-name" htmlFor={id}>{name}</label>
      <div className="row-body">
        {value || !pick ? (
          <div className="field-line">
            <select id={id} className="field" value={value} onChange={(e) => onChange(e.target.value)}>
              <option value="">{pick ? 'Leave out' : 'Optional (leave out)'}</option>
              {values.map((v) => <option key={v} value={v}>{show(v)}</option>)}
            </select>
            {asked && (value === pick.likely
              ? <span className="stamp stamp-check" title="ListRight's likely guess: check it">Check</span>
              : <span className="stamp stamp-done">Confirmed</span>)}
            {!asked && pick?.value && value === pick.value && <span className="stamp stamp-sure">Sure</span>}
          </div>
        ) : (
          <div className="ask">
            <span className="stamp stamp-ask">Pick one</span>
            {candidates.map((v) => (
              <button key={v} type="button" className="chip" onClick={() => onChange(v)}>{show(v)}</button>
            ))}
            <select id={id} className="chip chip-other" value="" onChange={(e) => onChange(e.target.value)}
              aria-label={`Choose ${name} from eBay's list`}>
              <option value="">{candidates.length ? 'Other…' : 'Choose…'}</option>
              {values.map((v) => <option key={v} value={v}>{show(v)}</option>)}
            </select>
          </div>
        )}
        {!value && pick && similar.length > 0 && (
          <p className="row-hint">Similar products say {similar.slice(0, 3).map(show).join(', ')}</p>
        )}
      </div>
    </div>
  )
}
