import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { LoginForm, MyListings } from './Account'
import {
  analyze, analyzeSample, forgetSession, getChoices, logOut, LoginNeeded, readable, refreshSession, SAMPLE_URL, saveListing,
  similarSay, toPhotoPixels, writeListing, type Listing,
} from './api'
import { DetailRow } from './DetailRow'
import { ListingPreview } from './ListingPreview'

type Photo = { name: string; url: string; file?: File } // no file: the server's sample photo
type Tap = { x: number; y: number; shownX: number; shownY: number } // photo pixels + percent of shown size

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
        <h1 className="wordmark">List<b>Right</b></h1>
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
          <Proof />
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
  const aspects = choices.data?.[category] ?? {}
  // Only details ListRight looked at count as questions; the rest (Style) are optional dropdowns.
  const open = Object.keys(aspects).filter((a) => result?.details[a] && !details[a]).length
  const check = Object.keys(aspects).filter((a) => result?.details[a]?.likely && details[a] === result.details[a].likely).length

  return (
    <>
      <main className="tool">
        <section className="viewer" aria-label="Photo">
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
              <ul>
                <li className="ok">✓ Background removed</li>
                {result.problems.length === 0
                  ? <li className="ok">✓ Sharp, bright, item fills the frame</li>
                  : result.problems.map((p) => <li key={p.code} className="warn">{p.message}</li>)}
              </ul>
            </div>
          )}
        </section>

        <section className="sheet" aria-label="Listing">
          {!result ? <Explainer sample={sample} /> : (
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

function Explainer({ sample }: { sample: boolean }) {
  return (
    <div className="explainer">
      <h2>{sample ? 'Tap the lamp to start.' : 'Choose a photo, then tap the item.'}</h2>
      <p>ListRight cuts it out, checks the photo, and fills in the details buyers filter by, using only eBay's own values.</p>
      <ul>
        <li><b>Sure</b> details are filled in.</li>
        <li><b>Check</b> details are likely: glance at them.</li>
        <li><b>Pick one</b> means it can't tell: tap the right choice.</li>
      </ul>
    </div>
  )
}

const CUTOUT_URL = `${import.meta.env.BASE_URL}sample-cutout.jpg`

function Story({ view, onSample, onOwn }: { view: string; onSample: () => void; onOwn: () => void }) {
  return (
    <section className="story" aria-labelledby="story-title">
      <div className="story-text">
        <h2 id="story-title">Buyers filter. Make sure they find your item.</h2>
        <p>
          Typed details like “charcoal” or “wood” fall outside eBay's filters, so the buyers looking for exactly your
          item never see it. ListRight fills in eBay's own values from one photo.
        </p>
        <div className="story-actions">
          <button type="button" className="primary" aria-pressed={view === 'sample'} onClick={onSample}>Try it on a sample photo</button>
          <button type="button" className="secondary" aria-pressed={view === 'own'} onClick={onOwn}>Use your own photo</button>
        </div>
      </div>
      <figure className="search" aria-label="Illustration: the same lamp listed two ways in a filtered eBay search">
        <div className="search-bar"><span>eBay search</span><span className="search-q">floor lamp</span></div>
        <div className="search-filters"><span>Color: Black</span><span>Type: Floor Lamp</span></div>
        <div className="search-results">
          <div className="result miss">
            <img src={CUTOUT_URL} alt="" />
            <div><h3>Charcoal standing light</h3><p>Typed by hand: Color “charcoal”, Type “standing light”</p><b>✕ Hidden by both filters</b></div>
          </div>
          <div className="result hit">
            <img src={CUTOUT_URL} alt="" />
            <div><h3>Black Floor Lamp</h3><p>Filled in by ListRight: Color Black, Type Floor Lamp</p><b>✓ Shows up</b></div>
          </div>
        </div>
        <figcaption>The same lamp, listed two ways. An illustration of how filters match exact values.</figcaption>
      </figure>
      <ol className="steps">
        <li><b>Tap</b>Tap the item; it's cut out onto white.</li>
        <li><b>Check</b>Blurry, dark or too far away? It says what to fix.</li>
        <li><b>Confirm</b>eBay values only. Sure ones filled in, close calls for you to pick.</li>
        <li><b>Copy</b>A title and description with nothing made up.</li>
      </ol>
    </section>
  )
}

function Proof() {
  return (
    <section className="proof" aria-labelledby="proof-title">
      <h2 id="proof-title">Measured, not promised</h2>
      <dl>
        <div><dt>0 of 200</dt><dd>answers off eBay's list. A vision AI asked “what color?” gave a non-eBay color 1 time in 5.</dd></div>
        <div><dt>88%</dt><dd>of the colors it fills in are right. When it can't tell, the right one is in its 2–3 choices 91% of the time.</dd></div>
        <div><dt>0 of 20</dt><dd>titles with made-up words. Every description sentence is fact-checked against what you confirmed.</dd></div>
      </dl>
      <p className="fine">
        Measured on 200 catalog products ListRight never trained on; a test on real phone photos is still to come.
        Free, open models (SAM 2.1, SigLIP 2, Qwen3.5-0.8B). Catalog and sample photo: Amazon Berkeley Objects (CC BY 4.0).{' '}
        <a href="https://github.com/divtandon/ListRight">Code and full results</a>
      </p>
    </section>
  )
}
