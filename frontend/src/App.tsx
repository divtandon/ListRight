import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useId, useRef, useState, type MouseEvent } from 'react'
import { LoginForm, MyListings } from './Account'
import {
  analyze, analyzeSample, findCategories, forgetSession, getDetails, logOut, LoginNeeded, refreshSession, SAMPLE_URL, saveListing,
  similarSay, toPhotoPixels, writeListing, type EbayCategory, type Listing,
} from './api'
import { DetailRow, TextRow } from './DetailRow'
import { ListingPreview } from './ListingPreview'

type Photo = { name: string; url: string; file?: File } // no file: the server's sample photo
type Spot = { x: number; y: number; shownX: number; shownY: number } // photo pixels + percent of shown size
type Mark = Spot & { label: 0 | 1 } // an extra tap: 1 = part of the item, 0 = not
type Tap = Spot & { choice?: number; more?: Mark[] } // choice = one of SAM's outlines; more = the seller's fixes
const MAX_MARKS = 8 // the server takes up to 8 extra taps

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
          {view !== 'mine' && <a className="link" href="#story-title">How it works</a>}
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
          <div ref={tryRef} className="try">
            {view === 'sample' && <Lister key="sample" sample onError={signedOut} onOwn={() => go('own')} />}
            {view === 'own' && session === 'in' && <Lister key="own" onError={signedOut} />}
            {view === 'own' && session === 'out' && (
              <LoginForm onDone={() => { queryClient.clear(); setLogoutFailed(false); setSession('in') }} />
            )}
            {view === 'own' && session === 'checking' && <p className="status" role="status">Loading…</p>}
          </div>
          <Story view={view} onSample={() => go('sample')} onOwn={() => go('own')} />
          <Proof />
        </>
      )}
    </div>
  )
}

function Lister({ onError, sample = false, onOwn }: { onError: (e: Error) => void; sample?: boolean; onOwn?: () => void }) {
  const [photo, setPhoto] = useState<Photo | null>(sample ? { name: 'sample photo: a floor lamp', url: SAMPLE_URL } : null)
  const [tap, setTap] = useState<Tap | null>(null)
  const [last, setLast] = useState<Listing | null>(null) // stays on screen while a fix is cut out again
  const [fixing, setFixing] = useState<'add' | 'remove' | null>(null) // tapping parts to add or remove
  const [marks, setMarks] = useState<Mark[]>([])
  const [what, setWhat] = useState('') // the seller's words for the item; starts as what ListRight saw
  const [words, setWords] = useState('') // `what`, once typing pauses
  const [picked, setPicked] = useState<EbayCategory | null>(null) // a category the seller chose
  const [answers, setAnswers] = useState<Record<string, Record<string, string>>>({}) // category id -> detail -> value
  const img = useRef<HTMLImageElement>(null)
  const group = useId()

  const run = useMutation({
    mutationFn: (t: Tap) => (photo?.file
      ? analyze(photo.file, t.x, t.y, t.choice, t.more)
      : analyzeSample(t.x, t.y, t.choice, t.more)),
    onSuccess: (listing: Listing) => {
      setLast(listing)
      setWhat(listing.caption)
      setWords(listing.caption)
      setPicked(null)
      setAnswers({})
      write.reset()
    },
    onError,
  })
  const result = run.data ?? last
  const refining = run.isPending && !!last
  function startOver() {
    run.reset()
    write.reset()
    setLast(null)
    setFixing(null)
    setMarks([])
  }
  function cutAgain(t: Tap) {
    setFixing(null)
    run.mutate(t)
  }

  // eBay is asked again only after typing pauses, and only for words the seller changed.
  useEffect(() => {
    const t = setTimeout(() => setWords(what), 400)
    return () => clearTimeout(t)
  }, [what])
  const edited = !!result && words.trim() !== '' && words !== result.caption
  const found = useQuery({
    queryKey: ['categories', words.trim().toLowerCase()],
    queryFn: () => findCategories(words),
    enabled: edited,
    staleTime: Infinity,
  })
  const options = edited ? (found.data ?? []) : (result?.suggestions ?? [])
  // The seller's choice while it is still offered; otherwise the best match for the current words.
  const category = picked && options.some((c) => c.id === picked.id) ? picked : (options[0] ?? null)

  const info = useQuery({
    queryKey: ['details', category?.id, run.submittedAt],
    queryFn: () => getDetails(category!.id, result!.vector),
    enabled: !!category && !!result?.vector.length,
    staleTime: Infinity,
  })
  const rows = info.data?.rows ?? []
  const guess = (r: (typeof rows)[number]) => r.pick?.value ?? r.pick?.likely ?? ''
  const valueOf = (r: (typeof rows)[number]) => answers[category?.id ?? '']?.[r.name] ?? guess(r)
  const missing = rows.filter((r) => r.required && !valueOf(r).trim()).map((r) => r.name)
  const confirmed = () => Object.fromEntries(rows.map((r) => [r.name, valueOf(r).trim()]).filter(([, v]) => v))
  function answer(name: string, value: string) {
    setAnswers((a) => ({ ...a, [category!.id]: { ...a[category!.id], [name]: value } }))
    write.reset()
  }

  const write = useMutation({
    // `what`: the seller's words for the item; outside our 10 categories they name it in the title
    mutationFn: () => writeListing(category!.id, confirmed(), (result?.matches ?? []).map((m) => m.item_id), what),
    onError,
  })
  // predicted vs final is the user-study record: what ListRight filled in next to what the seller kept.
  const save = useMutation({
    mutationFn: () => saveListing({
      category: category!.name, title: write.data!.title, description: write.data!.description,
      predicted: { Category: result!.suggestions[0]?.name ?? null,
        ...Object.fromEntries(rows.filter((r) => r.pick).map((r) => [r.name, guess(r) || null])) },
      final: { Category: category!.name, ...confirmed() },
      photo_jpeg: result!.cutout_jpeg,
    }),
    onError,
  })

  useEffect(() => () => { if (photo?.file) URL.revokeObjectURL(photo.url) }, [photo])

  function choose(file: File | undefined) {
    if (!file) return
    setPhoto({ name: file.name, file, url: URL.createObjectURL(file) })
    setTap(null)
    startOver()
  }

  function onTap(event: MouseEvent<HTMLButtonElement>) {
    const el = img.current
    if (!el || run.isPending || !el.naturalWidth) return // photo not loaded yet: no size to scale by
    const box = el.getBoundingClientRect()
    // A keyboard "click" has no pointer position (detail 0): use the middle of the photo
    const [cx, cy] = event.detail === 0 ? [box.left + box.width / 2, box.top + box.height / 2] : [event.clientX, event.clientY]
    const { x, y } = toPhotoPixels(cx, cy, box, { width: el.naturalWidth, height: el.naturalHeight })
    const t = { x, y, shownX: (100 * (cx - box.left)) / box.width, shownY: (100 * (cy - box.top)) / box.height }
    if (fixing) {
      if (marks.length < MAX_MARKS) setMarks((m) => [...m, { ...t, label: fixing === 'add' ? 1 : 0 }])
      return
    }
    setTap(t)
    run.mutate(t)
  }

  // Catalog products only say something about our own 10 categories (the first suggestion when the picker is sure).
  const ours = !!result?.category.value && category?.id === result.suggestions[0]?.id
  const anotherPhoto = !sample && (
    <label className="link">
      <input type="file" accept="image/jpeg,image/png" onChange={(e) => choose(e.target.files?.[0])} />
      choose another photo
    </label>
  )

  return (
    <main className="tool">
      <section className="viewer" aria-label="Photo">
        {!photo && (
          <label className="dropzone">
            <input type="file" accept="image/jpeg,image/png" onChange={(e) => choose(e.target.files?.[0])} />
            <span className="dropzone-title">Choose a photo</span>
            <span className="dropzone-hint">Straight from your phone is fine. ListRight removes the background.</span>
          </label>
        )}

        {photo && result?.cutout_jpeg && !fixing ? (
          <>
            <div className="studio" aria-busy={refining}>
              <img className="cutout" src={`data:image/jpeg;base64,${result.cutout_jpeg}`} alt="The item cut out onto a white background" />
            </div>
            {refining && <p className="status" role="status">Cutting it out again…</p>}
            {tap && !refining && result.outlines.some((o) => o.index !== result.outline) && (
              <div className="outlines" role="group" aria-label="Other outlines of the item">
                <p>Not the right outline? Pick the one that's your item:</p>
                {result.outlines.map((o) => (
                  <button key={o.index} type="button" aria-pressed={o.index === result.outline}
                    aria-label={o.index === result.outline ? 'Outline shown now' : `Use outline ${o.index + 1}`}
                    onClick={() => { if (o.index !== result.outline) { setMarks([]); cutAgain({ ...tap, choice: o.index, more: [] }) } }}>
                    <img src={`data:image/jpeg;base64,${o.jpeg}`} alt="" />
                  </button>
                ))}
              </div>
            )}
            {tap && !refining && (
              <p className="fix">
                Part missing, or something extra?{' '}
                <button type="button" className="link" onClick={() => setFixing('add')}>Add a part</button> or{' '}
                <button type="button" className="link" onClick={() => setFixing('remove')}>remove one</button>
              </p>
            )}
            <p className="redo">
              <img src={photo.url} alt="" />
              <span>
                Wrong item cut out?{' '}
                <button type="button" className="link" onClick={startOver}>Tap a different spot</button>
                {anotherPhoto && <> or {anotherPhoto}</>}
              </span>
            </p>
          </>
        ) : photo && (
          <>
            <button type="button" className="tap-target" onClick={onTap} disabled={run.isPending}
              aria-label={fixing === 'add' ? 'Tap a part the cut-out missed'
                : fixing === 'remove' ? "Tap something that isn't part of the item"
                : 'Tap the item you are selling (Enter uses the middle of the photo)'}>
              <img ref={img} src={photo.url} alt="" />
              {tap && <span className="tap-dot" style={{ left: `${tap.shownX}%`, top: `${tap.shownY}%` }} />}
              {fixing && marks.map((m, i) => (
                <span key={i} className={m.label ? 'mark add' : 'mark remove'} style={{ left: `${m.shownX}%`, top: `${m.shownY}%` }}>
                  {m.label ? '+' : '×'}
                </span>
              ))}
            </button>
            {fixing && tap ? (
              <div className="fix-bar">
                <div className="fix-mode" role="group" aria-label="What a tap does">
                  <button type="button" aria-pressed={fixing === 'add'} onClick={() => setFixing('add')}>+ Add a part</button>
                  <button type="button" aria-pressed={fixing === 'remove'} onClick={() => setFixing('remove')}>× Remove a part</button>
                </div>
                <p className="status" role="status">
                  {marks.length >= MAX_MARKS ? `That's the most taps (${MAX_MARKS}). Cut it out again to see the result.`
                    : fixing === 'add' ? 'Tap each part the cut-out missed, like the other cushions of a sofa.'
                    : "Tap what isn't part of the item, like the wall or the floor."}
                </p>
                <div className="fix-actions">
                  <button type="button" className="primary" disabled={!marks.length} onClick={() => cutAgain({ ...tap, more: marks })}>
                    Cut it out again
                  </button>
                  {marks.length > 0 && <button type="button" className="link" onClick={() => setMarks((m) => m.slice(0, -1))}>Undo last tap</button>}
                  <button type="button" className="link" onClick={() => { setFixing(null); setMarks(tap.more ?? []) }}>Cancel</button>
                </div>
              </div>
            ) : (
            <div className="stage-bar">
              <p className="status" role="status">
                {run.isPending ? 'Cutting out the item and working out what it is…'
                  : sample ? 'Tap the lamp, the item for sale.' : 'Tap the item you are selling.'}
              </p>
              {anotherPhoto}
            </div>
            )}
          </>
        )}
        {sample && (
          <p className="hint credit">A catalog lamp pasted into a room photo, from Amazon Berkeley Objects (CC BY 4.0).</p>
        )}

        {run.isError && <p className="error" role="alert">{run.error.message}</p>}

        {result && (
          <div className="photo-check">
            {result.problems.length > 0 && (
              <div className="tips" role="note">
                <h2>{result.problems.length === 1 ? 'One thing' : `${result.problems.length} things`} would make this photo better</h2>
                <ul>{result.problems.map((p) => <li key={p.code}>{p.message}</li>)}</ul>
              </div>
            )}
            <p className="done">✓ Background removed{result.problems.length === 0 && '. Sharp, bright, and the item fills the frame.'}</p>
          </div>
        )}
      </section>

      <section className="sheet" aria-label="Listing">
        {!result ? <Explainer sample={sample} /> : (
          <>
            <div className="step">
              <h2 className="step-title"><span className="step-n" aria-hidden="true">1</span>What is it?</h2>
              <p className="hint">A few words are enough. They decide which eBay category it goes in.</p>
              <input className="what" value={what} maxLength={100} aria-label="What is it?"
                onChange={(e) => { setWhat(e.target.value); write.reset() }} />
              <p className="saw">
                {what === result.caption
                  ? 'ListRight wrote this from the photo. Change it if it is wrong.'
                  : <>ListRight saw <q>{result.caption}</q>.</>}
              </p>
              {found.isFetching && <p className="hint" role="status">Asking eBay…</p>}
              {found.isError && <p className="error" role="alert">{found.error.message}</p>}
              {options.length > 0 && (
                <fieldset className="cats">
                  <legend className="visually-hidden">eBay category</legend>
                  {options.map((c) => (
                    <label key={c.id} className={c.id === category?.id ? 'cat on' : 'cat'}>
                      <input type="radio" name={group} checked={c.id === category?.id}
                        onChange={() => { setPicked(c); write.reset() }} />
                      <span><strong>{c.name}</strong><small>{c.path.split(' > ').slice(0, -1).join(' › ')}</small></span>
                    </label>
                  ))}
                </fieldset>
              )}
              {result && options.length === 0 && !found.isFetching && (
                <p className="hint">eBay has no category for these words. Try other words, like “floor lamp”.</p>
              )}
            </div>

            {category && (
              <div className="step">
                <h2 className="step-title"><span className="step-n" aria-hidden="true">2</span>Details buyers filter by</h2>
                <p className="hint">Only eBay's own values for {category.name}, so the item shows up when buyers filter.</p>
                {info.isPending && <p className="status" role="status">Getting eBay's details for {category.name}…</p>}
                {info.isError && <p className="error" role="alert">{info.error.message}</p>}
                {rows.length > 0 && (
                  <div className="rows">
                    {rows.map((r) => r.values.length ? (
                      <DetailRow key={`${category.id}-${r.name}`} name={r.name} values={r.values} value={valueOf(r)}
                        onChange={(v) => answer(r.name, v)} pick={r.pick ?? undefined} required={r.required}
                        similar={ours ? similarSay(result.matches, r.name, r.values) : []} />
                    ) : (
                      <TextRow key={`${category.id}-${r.name}`} name={r.name} value={valueOf(r)}
                        onChange={(v) => answer(r.name, v)} required={r.required} />
                    ))}
                  </div>
                )}
                {info.data && rows.length === 0 && (
                  <p className="hint">eBay requires no details for {category.name}, and buyers can't filter it by type or color.</p>
                )}
                {info.data && info.data.more.length > 0 && (
                  <details className="more">
                    <summary>{info.data.more.length} more details eBay accepts for {category.name}</summary>
                    <p>{info.data.more.slice(0, 12).join(', ')}{info.data.more.length > 12 ? ', …' : ''}. Add any you know when you list on eBay.</p>
                  </details>
                )}
              </div>
            )}

            <button type="button" className={write.data ? 'secondary wide' : 'primary'}
              disabled={!category || !info.data || missing.length > 0 || write.isPending}
              onClick={() => { save.reset(); write.mutate() }}>
              {write.isPending ? 'Writing…' : write.data ? 'Write it again' : 'Write title and description'}
            </button>
            {info.data && missing.length > 0 && <p className="needs">Add {joinAnd(missing)} to continue: eBay requires {missing.length === 1 ? 'it' : 'them'}.</p>}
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
              <p>A small vision model (Florence-2) describes the photo in words, and eBay suggests the categories that fit those words. For the 10 home categories ListRight was trained on, its own picker goes first when it is sure. Details come only from eBay's list for the category you choose. Color is marked Sure only in those 10 categories, where at most 1 in 10 such answers was wrong in testing; elsewhere it is a likely guess marked Check. Type is always Check. Other required details offer a short list, and Brand is typed.</p>
              {ours && result.matches.length > 0 && (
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
            </details>
          </>
        )}
      </section>
    </main>
  )
}

/** ["Type", "Brand", "Color"] -> "Type, Brand and Color" */
const joinAnd = (xs: string[]) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`)

function Explainer({ sample }: { sample: boolean }) {
  return (
    <div className="explainer">
      <h2>{sample ? 'Tap the lamp to start.' : 'Choose a photo, then tap the item.'}</h2>
      <p>ListRight cuts the item out, says what it sees, finds the eBay category, and fills in the details buyers filter by, using only eBay's own values.</p>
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
