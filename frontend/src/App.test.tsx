import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { readable, similarSay, toPhotoPixels, type Details, type Draft, type Listing } from './api'
import App from './App'
import { DetailRow, TextRow } from './DetailRow'

const match = (id: string, color: string) =>
  ({ item_id: id, item_name: `Gaming Chair ${id}`, brand: 'Umi', color, material: '', style: '', similarity: 0.84 })

const chairs = { id: '54235', name: 'Chairs', path: 'Home & Garden > Furniture > Chairs' }
const gaming = { id: '171833', name: 'Gaming Chairs', path: 'Video Games & Consoles > Video Game Accessories > Gaming Chairs' }
const fans = { id: '176937', name: 'Ceiling Fans', path: 'Home & Garden > Lamps, Lighting & Ceiling Fans > Ceiling Fans' }

const colorPick = { value: null, score: 0.11, margin: 0.003, runner_up: 'White', guess: 'Black', options: ['Black', 'White'], likely: null }
const listing: Listing = {
  problems: [{ code: 'blurry', message: 'Photo looks blurry. Hold the phone still.' }],
  category: { value: 'CHAIR', score: 0.1, margin: 0.04, runner_up: 'SOFA', guess: 'CHAIR', options: ['CHAIR'], likely: null },
  matches: [match('B1', 'white'), match('B2', 'Gray'), match('B3', 'White'), match('B4', 'Hunter')],
  values_source: 'eBay Taxonomy API, EBAY_US',
  cutout_jpeg: 'AAAA',
  caption: 'A black and white office chair in a room.',
  suggestions: [chairs, gaming],
  vector: [0.1, 0.2],
  outline: 0,
  outlines: [],
}
const details: Details = {
  category: chairs,
  rows: [
    { name: 'Brand', required: true, values: [], pick: null },
    { name: 'Type', required: true, values: ['Accent Chair', 'Office Chair'],
      pick: { value: null, score: 0.1, margin: 0.02, runner_up: 'Accent Chair', guess: 'Office Chair', options: ['Office Chair'], likely: 'Office Chair' } },
    { name: 'Color', required: false, values: ['Black', 'Gray', 'White'], pick: colorPick },
  ],
  more: ['Material', 'Style'],
}
const draft: Draft = { title: 'Black Office Chair', description: 'A black office chair.', used_fallback: false,
  rejected: [{ term: 'durable', where: 'description' }] }

describe('toPhotoPixels', () => {
  it('scales a tap on the shown photo to the real photo', () => {
    // 3024x4032 photo shown at 300x400, tapped at its middle
    const shown = { left: 10, top: 20, width: 300, height: 400 }
    expect(toPhotoPixels(160, 220, shown, { width: 3024, height: 4032 })).toEqual({ x: 1512, y: 2016 })
  })

  it('keeps a tap on the very edge inside the photo', () => {
    const shown = { left: 0, top: 0, width: 100, height: 100 }
    expect(toPhotoPixels(100, 100, shown, { width: 50, height: 50 })).toEqual({ x: 49, y: 49 })
  })
})

it('turns category ids into words', () => {
  expect(readable('WALL_ART')).toBe('Wall art')
})

it('reads what similar products say as eBay values, most common first', () => {
  expect(similarSay(listing.matches, 'Color', ['Black', 'Gray', 'White'])).toEqual(['White', 'Gray'])
  expect(similarSay(listing.matches, 'Type', ['Office Chair'])).toEqual([]) // catalog has no Type
})

describe('DetailRow', () => {
  it('asks with both candidates as buttons and confirms the one tapped', async () => {
    const onChange = vi.fn()
    render(<DetailRow name="Color" values={['Black', 'White']} value="" onChange={onChange}
      pick={colorPick} similar={['White']} />)
    expect(screen.getByText('Pick one')).toBeInTheDocument()
    expect(screen.getByText('Similar products say White')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Black' }))
    expect(onChange).toHaveBeenCalledWith('Black')
  })

  it('stamps a detail the seller picked after ListRight was not sure as Confirmed', () => {
    render(<DetailRow name="Color" values={['Black', 'White']} value="Black" onChange={() => {}} pick={colorPick} />)
    expect(screen.getByText('Confirmed')).toBeInTheDocument()
    expect(screen.queryByText('Pick one')).not.toBeInTheDocument()
  })

  it('pre-fills a likely value with a Check stamp, and Confirmed once the seller changes it', () => {
    const pick = { ...colorPick, likely: 'Black' }
    const { rerender } = render(<DetailRow name="Color" values={['Black', 'White']} value="Black" onChange={() => {}} pick={pick} />)
    expect(screen.getByText('Check')).toBeInTheDocument()
    rerender(<DetailRow name="Color" values={['Black', 'White']} value="White" onChange={() => {}} pick={pick} />)
    expect(screen.getByText('Confirmed')).toBeInTheDocument()
  })

  it('offers the short list, at most three, and only eBay values', () => {
    const pick = { ...colorPick, options: ['Black', 'White', 'Gray', 'Brown', 'Teal'] }
    render(<DetailRow name="Color" values={['Black', 'White', 'Gray', 'Brown']} value="" onChange={() => {}} pick={pick} />)
    expect(screen.getAllByRole('button').map((b) => b.textContent)).toEqual(['Black', 'White', 'Gray'])
  })

  it('shows a detail ListRight did not predict as a plain optional dropdown', () => {
    render(<DetailRow name="Style" values={['Retro', 'Glam']} value="" onChange={() => {}} similar={['Retro']} />)
    expect(screen.queryByText('Pick one')).not.toBeInTheDocument()
    expect(screen.queryByText(/Similar products say/)).not.toBeInTheDocument()
    expect(screen.getByLabelText('Style')).toHaveValue('')
  })

  it('says when eBay requires a detail', () => {
    render(<DetailRow name="Type" values={['Desk Lamp']} value="" onChange={() => {}} required />)
    expect(screen.getByText('eBay requires it')).toBeInTheDocument()
  })

  it('takes a typed detail like Brand as text, with no guess', async () => {
    const onChange = vi.fn()
    render(<TextRow name="Brand" value="" onChange={onChange} required />)
    expect(screen.getByLabelText(/Brand/)).toHaveAttribute('placeholder', 'Brand, or Unbranded')
    await userEvent.type(screen.getByLabelText(/Brand/), 'H')
    expect(onChange).toHaveBeenCalledWith('H')
  })

  it('shows a confirmed value as a changeable field', () => {
    render(<DetailRow name="Type" values={['Accent Chair', 'Office Chair']} value="Office Chair" onChange={() => {}} />)
    expect(screen.getByLabelText('Type')).toHaveValue('Office Chair')
  })
})

describe('App', () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })

  const ok = (body: unknown) => new Response(JSON.stringify(body), { status: 200 })

  function setup(analyzeResponse: () => Promise<Response>, routes: Record<string, () => Response> = {}) {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      const route = Object.keys(routes).find((r) => url.endsWith(r))
      if (route) return routes[route]()
      if (url.includes('/uploads?')) return ok({ enabled: false }) // storage off: photo goes to /analyze
      if (url.endsWith('/auth/refresh')) return ok({ access_token: 'token-1', expires_in: 900 })
      if (url.includes('/categories?')) return ok([fans])
      if (url.endsWith('/details')) return ok(details)
      if (url.endsWith('/write')) return ok(draft)
      if (url.endsWith('/listings')) return ok({ id: 1 })
      return analyzeResponse()
    }))
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: () => 'blob:photo', revokeObjectURL: () => {} }))
    // jsdom loads no images and lays nothing out: pretend a 3024x4032 photo is shown at 300x400
    vi.spyOn(HTMLImageElement.prototype, 'naturalWidth', 'get').mockReturnValue(3024)
    vi.spyOn(HTMLImageElement.prototype, 'naturalHeight', 'get').mockReturnValue(4032)
    vi.spyOn(HTMLImageElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 300, 400))
    render(<QueryClientProvider client={new QueryClient()}><App /></QueryClientProvider>)
    return userEvent.setup()
  }

  async function pickAndTap(user: ReturnType<typeof userEvent.setup>) {
    await user.upload(await screen.findByLabelText(/Choose a photo/), new File(['x'], 'chair.jpg', { type: 'image/jpeg' }))
    await user.click(screen.getByRole('button', { name: /Tap the item/ }))
  }

  it('shows what it saw and eBay\'s categories, asks about unsure details, then writes from confirmed ones only', async () => {
    const user = setup(async () => ok(listing))
    await pickAndTap(user)
    expect(await screen.findByRole('textbox', { name: 'What is it?' })).toHaveValue(listing.caption)
    expect(screen.getByRole('radio', { name: /^Chairs/ })).toBeChecked()
    expect(screen.getByAltText(/cut out onto a white background/)).toBeInTheDocument()
    expect(screen.getByText('One thing would make this photo better')).toBeInTheDocument()

    await user.click(await screen.findByRole('button', { name: 'Black' }))
    expect(screen.getByRole('button', { name: 'Write title and description' })).toBeDisabled()
    expect(screen.getByText('Add Brand to continue: eBay requires it.')).toBeInTheDocument()
    await user.type(screen.getByLabelText(/Brand/), 'Unbranded')
    await user.click(screen.getByRole('button', { name: 'Write title and description' }))

    expect(await screen.findByText('Black Office Chair')).toBeInTheDocument()
    expect(screen.getByText(/Left out because you haven't confirmed it: durable/)).toBeInTheDocument()
    const writeCall = vi.mocked(fetch).mock.calls.find(([u]) => String(u).endsWith('/write'))!
    expect(JSON.parse(String(writeCall[1]?.body))).toEqual({
      category_id: '54235', details: { Brand: 'Unbranded', Type: 'Office Chair', Color: 'Black' },
      match_ids: ['B1', 'B2', 'B3', 'B4'],
      item: listing.caption, // the "What is it?" words, untouched here
    })
    const detailsCall = vi.mocked(fetch).mock.calls.find(([u]) => String(u).endsWith('/details'))!
    expect(JSON.parse(String(detailsCall[1]?.body))).toEqual({ category_id: '54235', vector: [0.1, 0.2] })
  })

  it('asks eBay again when the seller corrects what the item is, and picks its best match', async () => {
    const user = setup(async () => ok(listing))
    await pickAndTap(user)
    const what = await screen.findByRole('textbox', { name: 'What is it?' })
    await user.clear(what)
    await user.type(what, 'ceiling fan')
    expect(await screen.findByRole('radio', { name: /^Ceiling Fans/ }, { timeout: 2000 })).toBeChecked()
    expect(screen.getByText(/ListRight saw/)).toHaveTextContent(listing.caption)
    const lookup = vi.mocked(fetch).mock.calls.find(([u]) => String(u).includes('/categories?'))!
    expect(String(lookup[0])).toMatch(/\/categories\?q=ceiling%20fan$/)
    await waitFor(() => expect(vi.mocked(fetch).mock.calls.some(([, init]) =>
      String(init?.body).includes('"category_id":"176937"'))).toBe(true))
  })

  it('sends the tap in photo pixels', async () => {
    const user = setup(async () => ok(listing))
    await pickAndTap(user)
    await screen.findByRole('heading', { name: 'What is it?' })
    const analyzeCall = vi.mocked(fetch).mock.calls.find(([u]) => String(u).includes('/analyze'))!
    expect(String(analyzeCall[0])).toMatch(/\/analyze\?x=\d+&y=\d+$/)
  })

  it('cuts out the outline the seller picks instead', async () => {
    const outlines = [{ index: 0, jpeg: 'AAAA' }, { index: 2, jpeg: 'BBBB' }]
    const user = setup(async () => ok({ ...listing, outline: 0, outlines }))
    await pickAndTap(user)
    expect(await screen.findByRole('button', { name: 'Outline shown now' })).toHaveAttribute('aria-pressed', 'true')
    await user.click(screen.getByRole('button', { name: 'Use outline 3' }))
    await waitFor(() => expect(vi.mocked(fetch).mock.calls.filter(([u]) => String(u).includes('/analyze'))).toHaveLength(2))
    const again = vi.mocked(fetch).mock.calls.filter(([u]) => String(u).includes('/analyze'))[1]
    expect(String(again[0])).toMatch(/\/analyze\?x=\d+&y=\d+&choice=2$/) // same tap, other outline
  })

  it('adds and removes parts with extra taps, keeping the old cut-out while it cuts again', async () => {
    let calls = 0
    let finish: (r: Response) => void = () => {}
    const user = setup(() => (++calls === 1 ? Promise.resolve(ok(listing)) : new Promise<Response>((r) => { finish = r })))
    await pickAndTap(user)
    await user.click(await screen.findByRole('button', { name: 'Add a part' }))
    await user.click(screen.getByRole('button', { name: 'Tap a part the cut-out missed' }))
    await user.click(screen.getByRole('button', { name: '× Remove a part' }))
    await user.click(screen.getByRole('button', { name: "Tap something that isn't part of the item" }))
    await user.click(screen.getByRole('button', { name: 'Cut it out again' }))

    expect(screen.getByAltText(/cut out onto a white background/)).toBeInTheDocument() // no jump back to the photo
    expect(screen.getByRole('status')).toHaveTextContent('Cutting it out again')
    const again = vi.mocked(fetch).mock.calls.filter(([u]) => String(u).includes('/analyze'))[1]
    expect(String(again[0])).toMatch(/&more=\d+,\d+,1;\d+,\d+,0$/) // one tap to add, one to remove
    finish(ok(listing))
    expect(await screen.findByRole('button', { name: 'Add a part' })).toBeInTheDocument()
  })

  it('offers no outlines when SAM had only the one it used', async () => {
    const user = setup(async () => ok({ ...listing, outline: 0, outlines: [{ index: 0, jpeg: 'AAAA' }] }))
    await pickAndTap(user)
    await screen.findByRole('heading', { name: 'What is it?' })
    expect(screen.queryByRole('group', { name: 'Other outlines of the item' })).toBeNull()
  })

  it("shows the server's reason when it refuses the photo", async () => {
    const user = setup(async () => new Response(JSON.stringify({ detail: 'body must be a JPEG or PNG photo' }), { status: 415 }))
    await pickAndTap(user)
    expect(await screen.findByRole('alert')).toHaveTextContent('body must be a JPEG or PNG photo')
  })

  it('says how to start the server when it cannot be reached', async () => {
    const user = setup(async () => { throw new TypeError('Failed to fetch') })
    await pickAndTap(user)
    expect(await screen.findByRole('alert')).toHaveTextContent(/Can't reach the ListRight server/)
  })

  const loggedOut = { '/auth/refresh': () => new Response(JSON.stringify({ detail: 'please log in again' }), { status: 401 }) }

  it('shows a logged-out visitor why to use it and the sample photo, without asking to log in', async () => {
    setup(async () => ok(listing), loggedOut)
    expect(screen.getByRole('heading', { name: /Make sure they find your item/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Try it on a sample photo' })).toBeInTheDocument()
    expect(await screen.findByText('Tap the lamp, the item for sale.')).toBeInTheDocument()
    expect(screen.queryByLabelText('Email')).not.toBeInTheDocument()
  })

  it('runs the sample without an account, offers your own photo instead of Save', async () => {
    const user = setup(async () => ok(listing), loggedOut)
    await user.click(await screen.findByRole('button', { name: /Tap the item/ }))
    await user.click(await screen.findByRole('button', { name: 'Black' }))
    await user.type(screen.getByLabelText(/Brand/), 'Unbranded')
    await user.click(screen.getByRole('button', { name: 'Write title and description' }))
    expect(await screen.findByText('Black Office Chair')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Save listing/ })).not.toBeInTheDocument()
    const analyzeCall = vi.mocked(fetch).mock.calls.find(([u]) => String(u).includes('/analyze'))!
    expect(String(analyzeCall[0])).toMatch(/\/analyze\?x=\d+&y=\d+&sample=true$/)
    expect(vi.mocked(fetch).mock.calls.some(([u]) => String(u).includes('/uploads'))).toBe(false)
    await user.click(screen.getByRole('button', { name: 'Now try a photo of your own' }))
    expect(await screen.findByLabelText('Email')).toBeInTheDocument()
  })

  it('asks a logged-out visitor to log in for their own photo, then shows the lister', async () => {
    const user = setup(async () => ok(listing), {
      ...loggedOut,
      '/auth/login': () => ok({ access_token: 'token-2', expires_in: 900 }),
    })
    await user.click(await screen.findByRole('button', { name: 'Use your own photo' }))
    await user.type(await screen.findByLabelText('Email'), 'me@example.com')
    await user.type(screen.getByLabelText('Password'), 'password1')
    await user.click(screen.getByRole('button', { name: 'Log in' }))
    expect(await screen.findByLabelText(/Choose a photo/)).toBeInTheDocument()
    const login = vi.mocked(fetch).mock.calls.find(([u]) => String(u).endsWith('/auth/login'))!
    expect(JSON.parse(String(login[1]?.body))).toEqual({ email: 'me@example.com', password: 'password1' })
  })

  it('sends the access token, and refreshes it once when it has expired', async () => {
    let analyzeCalls = 0
    const user = setup(async () => (++analyzeCalls === 1
      ? new Response(JSON.stringify({ detail: 'session expired' }), { status: 401 })
      : ok(listing)))
    await pickAndTap(user)
    await screen.findByRole('heading', { name: 'What is it?' })
    const calls = vi.mocked(fetch).mock.calls.filter(([u]) => String(u).includes('/analyze'))
    expect(calls).toHaveLength(2)
    expect(new Headers(calls[1][1]?.headers).get('Authorization')).toBe('Bearer token-1')
    expect(calls[1][1]?.credentials).toBe('include')
  })

  it('waits for a queued job and shows its result', async () => {
    let polls = 0
    const user = setup(async () => new Response(JSON.stringify({ job_id: 'j1' }), { status: 202 }), {
      '/jobs/j1': () => ok(++polls < 2 ? { status: 'running' } : { status: 'done', result: listing }),
    })
    await pickAndTap(user)
    expect(await screen.findByRole('heading', { name: 'What is it?' }, { timeout: 4000 })).toBeInTheDocument()
    expect(polls).toBe(2)
  })

  it('uploads the photo straight to storage, then analyzes it by key', async () => {
    const signed = 'http://localhost:8333/listright-uploads/uploads/5/abc?X-Amz-Signature=s'
    const user = setup(async () => ok(listing), {
      'content_type=image%2Fjpeg&size=1': () => ok({ enabled: true, url: signed, key: 'uploads/5/abc', headers: { 'Content-Type': 'image/jpeg' } }),
      'X-Amz-Signature=s': () => new Response(null, { status: 200 }),
    })
    await pickAndTap(user)
    expect(await screen.findByRole('heading', { name: 'What is it?' })).toBeInTheDocument()
    const calls = vi.mocked(fetch).mock.calls.map(([u, init]) => [String(u), init])
    const put = calls.find(([u]) => u === signed)!
    expect(put[1]).toMatchObject({ method: 'PUT', headers: { 'Content-Type': 'image/jpeg' } })
    expect(new Headers((put[1] as RequestInit).headers).has('Authorization')).toBe(false)
    const analyzeCall = calls.find(([u]) => (u as string).includes('/analyze?'))!
    expect(analyzeCall[0]).toContain('key=uploads%2F5%2Fabc')
    expect((analyzeCall[1] as RequestInit).body).toBeUndefined() // the photo didn't go through the API
  })

  it('shows the message of a job that failed after its retries', async () => {
    const message = 'something went wrong on our side; please try again'
    const user = setup(async () => new Response(JSON.stringify({ job_id: 'j1' }), { status: 202 }), {
      '/jobs/j1': () => ok({ status: 'failed', error: { code: 500, message } }),
    })
    await pickAndTap(user)
    expect(await screen.findByRole('alert', {}, { timeout: 4000 })).toHaveTextContent(message)
  })

  it('saves what ListRight predicted next to what the seller kept', async () => {
    const user = setup(async () => ok(listing))
    await pickAndTap(user)
    await user.click(await screen.findByRole('button', { name: 'White' }))
    await user.type(screen.getByLabelText(/Brand/), 'Unbranded')
    await user.click(screen.getByRole('button', { name: 'Write title and description' }))
    await user.click(await screen.findByRole('button', { name: 'Save listing' }))
    expect(await screen.findByRole('button', { name: 'Saved to My listings' })).toBeDisabled()
    const save = vi.mocked(fetch).mock.calls.find(([u]) => String(u).endsWith('/listings'))!
    expect(JSON.parse(String(save[1]?.body))).toEqual({
      category: 'Chairs', title: 'Black Office Chair', description: 'A black office chair.',
      predicted: { Category: 'Chairs', Type: 'Office Chair', Color: null },
      final: { Category: 'Chairs', Brand: 'Unbranded', Type: 'Office Chair', Color: 'White' },
      photo_jpeg: 'AAAA',
    })
  })

  it('does not replay a request when the refreshed session is a different account', async () => {
    const jwt = (sub: string) => `h.${btoa(JSON.stringify({ sub }))}.s`
    let refreshes = 0
    const user = setup(async () => new Response(JSON.stringify({ detail: 'expired' }), { status: 401 }), {
      '/auth/refresh': () => ok({ access_token: jwt(++refreshes === 1 ? '1' : '2'), expires_in: 900 }),
    })
    await pickAndTap(user)
    expect(await screen.findByRole('button', { name: 'Log in' })).toBeInTheDocument()
    expect(vi.mocked(fetch).mock.calls.filter(([u]) => String(u).includes('/analyze'))).toHaveLength(1)
  })

  it('shares one refresh between requests that expire together', async () => {
    const { refreshSession } = await import('./api')
    let refreshes = 0
    vi.stubGlobal('fetch', vi.fn(async () => { refreshes++; return ok({ access_token: 't', expires_in: 900 }) }))
    expect(await Promise.all([refreshSession(), refreshSession()])).toEqual([true, true])
    expect(refreshes).toBe(1)
  })
})
