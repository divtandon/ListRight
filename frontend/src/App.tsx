import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { LoginForm, MyListings } from './Account'
import {
  analyze, analyzeSample, forgetSession, getChoices, logOut, LoginNeeded, readable, refreshSession, SAMPLE_URL, saveListing,
  similarSay, toPhotoPixels, writeListing, type Listing,
} from './api'
import { DetailRow } from './DetailRow'
import { ListingPreview } from './ListingPreview'
import { Barcode, Logo } from './Marks'

type Photo = { name: string; url: string; file?: File } // no file: the server's sample photo
type Tap = { x: number; y: number; shownX: number; shownY: number } // photo pixels + percent of shown size

const STEPS = ['Photo', 'Tap the item', 'Check the details', 'Title']

/** Anyone sees why ListRight exists and can try the sample photo; your own photo and saving need an account. */
export default function App() {
  const [session, setSession] = useState<'checking' | 'out' | 'in'>('checking')
  const [view, setView] = useState<'sample' | 'own' | 'mine'>('sample')
  const queryClient = useQueryClient()
  const tryRef = useRef<HTMLDivElement>(null)

  // Coming back within 7 days: the refresh cookie logs you straight in, to your own photo.
  useEffect(() => {
    refreshSession().then((ok) => { setSession(ok ? 'in' : 'out'); if (ok) setView('own') }, () => setSession('out'))
  }, [])

  function go(next: 'sample' | 'own') {
    setView(next)
    const smooth = !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    requestAnimationFrame(() => tryRef.current?.scrollIntoView?.({ behavior: smooth ? 'smooth' : 'auto', block: 'start' }))
  }

  const [logoutFailed, setLogoutFailed] = useState(false)
  function end() {
    forgetSession()
    queryClient.clear() // the next person on this browser must not see this one's listings
    setSession('out')
  }
  const signedOut = (e: Error) => { if (e instanceof LoginNeeded) end() }
  async function leave() {
    setLogoutFailed(!(await logOut()))
    end()
  }

  return (
    <div className="page">
      <header className="masthead">
        <h1 className="wordmark"><Logo />ListRight</h1>
        <nav className="account" aria-label="Account">
          {session === 'in' ? (
            <>
              <button type="button" className="link" aria-pressed={view === 'own'} onClick={() => setView('own')}>New listing</button>
              <button type="button" className="link" aria-pressed={view === 'mine'} onClick={() => setView('mine')}>My listings</button>
              <button type="button" className="link" onClick={leave}>Log out</button>
            </>
          ) : session === 'out' && view !== 'own' && ( // the form itself is showing: one Log in button is enough
            <button type="button" className="link" onClick={() => go('own')}>Log in</button>
          )}
        </nav>
      </header>
      {logoutFailed && session === 'out' && (
        <p className="error" role="alert">Couldn't reach the server to end your session. Log in and out again, or clear this site's cookies.</p>
      )}
      {view === 'mine' && session === 'in' ? <MyListings onError={signedOut} /> : (
        <>
          <Story view={view} onSample={() => go('sample')} onOwn={() => go('own')} />
          <div ref={tryRef} className="try">
            {view === 'sample' && <Lister key="sample" sample onError={signedOut} onOwn={() => go('own')} />}
            {view === 'own' && session === 'in' && <Lister key="own" onError={signedOut} />}
            {view === 'own' && session === 'out' && (
              <LoginForm onDone={() => { queryClient.clear(); setLogoutFailed(false); setSession('in') }} />
            )}
            {view === 'own' && session === 'checking' && <p className="status" role="status">Loading…</p>}
          </div>
          <Evidence />
        </>
      )}
    </div>
  )
}

function Lister({ onError, sample = false, onOwn }: { onError: (e: Error) => void; sample?: boolean; onOwn?: () => void }) {
  const [photo, setPhoto] = useState<Photo | null>(sample ? { name: 'sample photo: a floor lamp', url: SAMPLE_URL } : null)
  const [tap, setTap] = useState<Tap | null>(null)
  const [category, setCategory] = useState('')
  const [details, setDetails] = useState<Record<string, string>>({})
  const img = useRef<HTMLImageElement>(null)

  const choices = useQuery({ queryKey: ['choices'], queryFn: getChoices, staleTime: Infinity })
  const run = useMutation({
    mutationFn: (t: Tap) => (photo?.file ? analyze(photo.file, t.x, t.y) : analyzeSample(t.x, t.y)),
    onSuccess: (listing: Listing) => {
      setCategory(listing.category.value ?? '')
      setDetails(Object.fromEntries(
        Object.entries(listing.details).flatMap(([a, p]) => { const v = p.value ?? p.likely; return v ? [[a, v]] : [] })))
      write.reset()
    },
    onError,
  })
  const confirmed = () => Object.fromEntries(Object.entries(details).filter(([, v]) => v))
  const write = useMutation({
    mutationFn: () => writeListing(category, confirmed(), (run.data?.matches ?? []).map((m) => m.item_id)),
    onError,
  })
  // predicted vs final is the user-study record: what ListRight filled in next to what the seller kept.
  const save = useMutation({
    mutationFn: () => saveListing({
      category, title: write.data!.title, description: write.data!.description,
      predicted: { Category: run.data!.category.value,
        ...Object.fromEntries(Object.entries(run.data!.details).map(([a, p]) => [a, p.value ?? p.likely])) },
      final: { Category: category, ...confirmed() },
      photo_jpeg: run.data!.cutout_jpeg,
    }),
    onError,
  })

  useEffect(() => () => { if (photo?.file) URL.revokeObjectURL(photo.url) }, [photo])

  function choose(file: File | undefined) {
    if (!file) return
    setPhoto({ name: file.name, file, url: URL.createObjectURL(file) })
    setTap(null)
    run.reset()
    write.reset()
  }

  function onTap(event: MouseEvent<HTMLButtonElement>) {
    const el = img.current
    if (!el || run.isPending || !el.naturalWidth) return // photo not loaded yet: no size to scale by
    const box = el.getBoundingClientRect()
    // A keyboard "click" has no pointer position (detail 0): use the middle of the photo
    const [cx, cy] = event.detail === 0 ? [box.left + box.width / 2, box.top + box.height / 2] : [event.clientX, event.clientY]
    const { x, y } = toPhotoPixels(cx, cy, box, { width: el.naturalWidth, height: el.naturalHeight })
    const t = { x, y, shownX: (100 * (cx - box.left)) / box.width, shownY: (100 * (cy - box.top)) / box.height }
    setTap(t)
    run.mutate(t)
  }

  function changeCategory(next: string) {
    setCategory(next)
    const keep = choices.data?.[next] ?? {}
    setDetails((d) => Object.fromEntries(Object.entries(d).filter(([a, v]) => keep[a]?.includes(v))))
    write.reset()
  }

  const result = run.data
  const step = !photo ? 0 : !result ? 1 : !write.data ? 2 : 3
  const aspects = choices.data?.[category] ?? {}
  // Only details ListRight looked at count as questions; the rest (Style) are optional dropdowns.
  const open = Object.keys(aspects).filter((a) => result?.details[a] && !details[a]).length
  const check = Object.keys(aspects).filter((a) => result?.details[a]?.likely && details[a] === result.details[a].likely).length

  return (
    <>
      <div className="masthead">
        <ol className="steps" aria-label="Progress">
          {STEPS.map((s, i) => (
            <li key={s} className={i < step ? 'done' : i === step ? 'current' : ''} aria-current={i === step ? 'step' : undefined}>
              {s}
            </li>
          ))}
        </ol>
      </div>

      <main className="workspace">
        <div className="label-head">
          <dl>
            <div><dt>From</dt><dd>{photo ? photo.name : 'your phone photo'}</dd></div>
            <div><dt>Background</dt><dd>{result ? 'removed' : 'after your tap'}</dd></div>
            <div><dt>Photo check</dt><dd>{!result ? 'after your tap'
              : result.problems.length ? `${result.problems.length} to fix` : 'passed'}</dd></div>
          </dl>
          <Barcode />
        </div>
        <section className="stage" aria-label="Photo">
          {!photo && (
            <label className="dropzone">
              <input type="file" accept="image/jpeg,image/png" onChange={(e) => choose(e.target.files?.[0])} />
              <span className="dropzone-title">Choose a photo</span>
              <span className="dropzone-hint">Straight from your phone is fine. ListRight removes the background.</span>
            </label>
          )}

          {photo && result?.cutout_jpeg ? (
            <div className="studio">
              <img className="cutout" src={`data:image/jpeg;base64,${result.cutout_jpeg}`} alt="The item cut out onto a white background" />
              <button type="button" className="original" onClick={() => { run.reset(); write.reset() }}
                aria-label="Show the original photo to tap a different spot">
                <img src={photo.url} alt="" />
                {tap && <span className="tap-dot small" style={{ left: `${tap.shownX}%`, top: `${tap.shownY}%` }} />}
                <span className="original-label">Tap a different spot</span>
              </button>
            </div>
          ) : photo && (
            <button type="button" className="tap-target" onClick={onTap} disabled={run.isPending}
              aria-label="Tap the item you are selling (Enter uses the middle of the photo)">
              <img ref={img} src={photo.url} alt="" />
              {tap && <span className="tap-dot" style={{ left: `${tap.shownX}%`, top: `${tap.shownY}%` }} />}
            </button>
          )}

          {photo && (
            <div className="stage-bar">
              <p className="status" role="status">
                {run.isPending ? 'Cutting out the item and reading the details…'
                  : result ? '' : sample ? 'Tap the lamp, the item for sale.' : 'Tap the item you are selling.'}
              </p>
              {!sample && (
                <label className="link">
                  <input type="file" accept="image/jpeg,image/png" onChange={(e) => choose(e.target.files?.[0])} />
                  Choose another photo
                </label>
              )}
            </div>
          )}
          {sample && (
            <p className="hint credit">A catalog lamp pasted into a room photo, from Amazon Berkeley Objects (CC BY 4.0).</p>
          )}

          {run.isError && <p className="error" role="alert">{run.error.message}</p>}

          {result && (
            <div className="photo-check">
              <h2>Photo check</h2>
              {result.problems.length === 0
                ? <p className="ok">Sharp, bright enough, and the item fills the frame.</p>
                : <ul>{result.problems.map((p) => <li key={p.code}>{p.message}</li>)}</ul>}
            </div>
          )}
        </section>

        <section className="panel" aria-label="Listing">
          {!result ? <Explainer /> : (
            <>
              <h2 className="panel-title">Check the details</h2>
              <p className="panel-lede">
                {open + check === 0 ? 'Everything is filled in. Change anything that looks wrong.'
                  : [open && `${open} ${open === 1 ? 'detail needs' : 'details need'} your answer; unanswered ones are left out.`,
                    check && `${check} ${check === 1 ? 'is a likely guess' : 'are likely guesses'}: check ${check === 1 ? 'it' : 'them'}.`]
                    .filter(Boolean).join(' ')}
              </p>

              <div className="rows">
                <DetailRow name="Category" values={Object.keys(choices.data ?? {})} value={category}
                  onChange={changeCategory} pick={result.category} show={readable} />
                {Object.entries(aspects).map(([aspect, values]) => (
                  <DetailRow key={`${category}-${aspect}`} name={aspect} values={values} value={details[aspect] ?? ''}
                    onChange={(v) => { setDetails((d) => ({ ...d, [aspect]: v })); write.reset() }}
                    pick={result.details[aspect]} similar={similarSay(result.matches, aspect, values)} />
                ))}
              </div>
              {choices.isError && <p className="error" role="alert">{choices.error.message}</p>}

              <button type="button" className={write.data ? 'secondary wide' : 'primary'} disabled={!category || write.isPending} onClick={() => { save.reset(); write.mutate() }}>
                {write.isPending ? 'Writing…' : write.data ? 'Write it again' : 'Write title and description'}
              </button>
              {write.isError && <p className="error" role="alert">{write.error.message}</p>}
              {write.data && <ListingPreview draft={write.data} />}
              {write.data && sample && (
                <button type="button" className="primary" onClick={onOwn}>Now try a photo of your own</button>
              )}
              {write.data && !sample && (
                <button type="button" className="primary" disabled={save.isPending || save.isSuccess} onClick={() => save.mutate()}>
                  {save.isSuccess ? 'Saved to My listings' : save.isPending ? 'Saving…' : 'Save listing'}
                </button>
              )}
              {save.isError && <p className="error" role="alert">{save.error.message}</p>}

              <details className="behind">
                <summary>How ListRight decided</summary>
                <p>Each detail is picked by comparing the cut-out with every value on eBay's list, with a correction learned from thousands of labelled catalog photos. Category and color are filled in when at most 1 in 10 such answers was wrong in testing. Close calls are pre-filled with a Check stamp (right about 2 times in 3) or offered as two or three choices. Type is always marked Check: its training labels come from product names, so it is never treated as certain. Style is up to you.</p>
                {result.matches.length > 0 && (
                  <>
                    <h3>Most similar catalog products</h3>
                    <p className="hint">The writer sees their titles for wording only. Their colors, brands and numbers are removed first.</p>
                    <ol className="matches">
                      {result.matches.map((m) => (
                        <li key={m.item_id}>
                          <span className="match-name" title={m.item_name}>{m.item_name}</span>
                          <span className="match-score">{Math.round(m.similarity * 100)}% alike</span>
                        </li>
                      ))}
                    </ol>
                  </>
                )}
                <p className="hint">Details: {result.values_source}</p>
              </details>
            </>
          )}
        </section>
      </main>
    </>
  )
}

function Explainer() {
  return (
    <div className="explainer">
      <h2>What you get</h2>
      <dl>
        <dt>A clean product photo</dt>
        <dd>The item cut out onto white, so buyers see the chair and not your room.</dd>
        <dt>A photo check</dt>
        <dd>Too dark, blurry, too small or too far away, with what to fix.</dd>
        <dt>Details buyers filter by</dt>
        <dd>Category, type, color and style from eBay's own lists. Clear calls are filled in; close calls come pre-filled for you to check, or as two or three choices to tap.</dd>
        <dt>A title that doesn't make things up</dt>
        <dd>Written only from details you confirmed. Anything else gets cut.</dd>
      </dl>
    </div>
  )
}

function Story({ view, onSample, onOwn }: { view: string; onSample: () => void; onOwn: () => void }) {
  return (
    <section className="story" aria-labelledby="story-title">
      <h2 id="story-title">Turn a phone photo into an eBay listing buyers can find.</h2>
      <p className="story-lede">
        Buyers narrow eBay search with filters like Color and Type, and an item shows up only when its details use
        eBay's own words. ListRight cuts the item out of your photo, fills in details only from eBay's list, and asks
        you when it isn't sure.
      </p>
      <div className="compare">
        <div className="compare-col them">
          <h3>A vision AI asked “what color?”</h3>
          <ul>
            <li><b>1 in 5</b> answers aren't eBay colors: “wood”, “cream”, “grey”. Buyers filtering by Brown or Gray miss those items.</li>
            <li><b>39%</b> of its colors are right.</li>
            <li>It always answers, even when it's guessing.</li>
          </ul>
        </div>
        <div className="compare-col us">
          <h3>ListRight</h3>
          <ul>
            <li><b>0</b> answers off eBay's list. It picks only from eBay's 16 colors.</li>
            <li><b>88%</b> of the colors it fills in are right. When it can't tell, it offers 2 or 3 to tap, and the right one is there 91% of the time.</li>
            <li>The title uses only details you confirmed: <b>0 of 20</b> had made-up words.</li>
          </ul>
        </div>
      </div>
      <p className="fine">
        Measured on 200 catalog products ListRight never trained on, against Qwen3.5-2B reading the same photos.
        A test on real phone photos is still to come.
      </p>
      <div className="story-actions">
        <button type="button" className="primary" aria-pressed={view === 'sample'} onClick={onSample}>Try it with a sample photo</button>
        <button type="button" className="secondary" aria-pressed={view === 'own'} onClick={onOwn}>Use your own photo</button>
      </div>
    </section>
  )
}

function Evidence() {
  return (
    <section className="evidence" aria-labelledby="evidence-title">
      <h2 id="evidence-title">How it decides</h2>
      <dl>
        <div><dt>Cut out first</dt><dd>You tap the item and SAM 2.1 cuts it out onto white, so the room around it doesn't sway the details.</dd></div>
        <div><dt>Pick only from eBay's list</dt><dd>SigLIP 2 compares the cut-out with every value eBay allows for that category, with a correction trained on labelled catalog photos.</dd></div>
        <div><dt>Fill in only when it's sure</dt><dd>A value is filled in only where at most 1 in 10 such answers was wrong in testing. Category is filled in for 99% of products and is right 96.5% of the time. Close calls come pre-filled with a Check stamp, or as 2 or 3 choices.</dd></div>
        <div><dt>Write only what you confirmed</dt><dd>The title is built from your confirmed details. A small open model (Qwen3.5-0.8B) writes the description, and any sentence that claims something you didn't confirm, like “durable” or “compact”, is cut.</dd></div>
      </dl>
      <p className="fine">
        Free, open models running on CPU. Catalog and sample photo: Amazon Berkeley Objects (CC BY 4.0).{' '}
        <a href="https://github.com/divtandon/ListRight">Code and full results</a>
      </p>
    </section>
  )
}
