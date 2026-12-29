import { z } from 'zod'

// Same shapes as the Python dataclasses in listright/ (Pick, Problem, Match, Draft).
// Parsing with zod means a server change that breaks these shows up as one clear error, not a blank page.
const Pick = z.object({
  value: z.string().nullable(), // null = not sure
  score: z.number(),
  margin: z.number().nullable(), // null when there was only one allowed value
  runner_up: z.string().nullable(),
  guess: z.string().nullable(),
  options: z.array(z.string()).default([]), // short list to offer when not sure, likeliest first
  likely: z.string().nullable().default(null), // not sure, but likely enough to pre-fill with a Check stamp
})

const Problem = z.object({ code: z.string(), message: z.string() })

const Match = z.object({
  item_id: z.string(),
  item_name: z.string(),
  brand: z.string(),
  color: z.string(),
  material: z.string(),
  style: z.string(),
  similarity: z.number(),
})

export const Draft = z.object({
  title: z.string(),
  description: z.string(),
  used_fallback: z.boolean(),
  rejected: z.array(z.object({ term: z.string(), where: z.string() })),
})

/** One of eBay's leaf categories: the ones a listing goes in. */
const EbayCategory = z.object({ id: z.string(), name: z.string(), path: z.string() })

export const Listing = z.object({
  problems: z.array(Problem),
  category: Pick, // our 10-category picker; its answer is suggestions[0] when it is sure
  matches: z.array(Match),
  values_source: z.string(),
  cutout_jpeg: z.string().nullable(),
  caption: z.string().default(''), // what ListRight saw, for the seller to correct
  suggestions: z.array(EbayCategory).default([]), // up to 3, best first
  vector: z.array(z.number()).default([]), // the cut-out's vector, sent back to /details
  outline: z.number().default(0), // which of SAM's outlines was cut out
  outlines: z.array(z.object({ index: z.number(), jpeg: z.string() })).default([]), // the ones the seller can switch to
})

/** The details eBay accepts for one category. values = eBay's list (empty: typed, like Brand). */
const Details = z.object({
  category: EbayCategory,
  rows: z.array(z.object({ name: z.string(), required: z.boolean(), values: z.array(z.string()), pick: Pick.nullable() })),
  more: z.array(z.string()), // the other details eBay accepts, left for the seller to add on eBay
})

export type Listing = z.infer<typeof Listing>
export type Pick = z.infer<typeof Pick>
export type Match = z.infer<typeof Match>
export type Draft = z.infer<typeof Draft>
export type EbayCategory = z.infer<typeof EbayCategory>
export type Details = z.infer<typeof Details>

// The built page is served by the API itself, so it calls the same address it came from; `npm run dev` (port 5173) calls the API on 8000
export const API_URL = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? 'http://localhost:8000' : '')

// The access token lives only in this variable (not localStorage), so injected scripts can't read it
// later; the long-lived refresh token is an httpOnly cookie the browser sends to /auth only.
let accessToken: string | null = null

/** Thrown when the user must log in (again). */
export class LoginNeeded extends Error {}

const Session = z.object({ access_token: z.string() })
const Queued = z.object({ job_id: z.string() })
// One shape per status: "done" always has a result, "failed" always has an error.
// TypeScript narrows on `status`, so job.result only exists where status is 'done'.
const Job = z.discriminatedUnion('status', [
  z.object({ status: z.literal('queued') }),
  z.object({ status: z.literal('running') }),
  z.object({ status: z.literal('done'), result: z.unknown() }),
  z.object({ status: z.literal('failed'), error: z.object({ code: z.number(), message: z.string() }) }),
])

async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  if (accessToken) headers.set('Authorization', `Bearer ${accessToken}`)
  try {
    return await fetch(`${API_URL}${path}`, { ...init, headers, credentials: 'include' })
  } catch {
    throw new Error(`Can't reach the ListRight server at ${API_URL || location.origin}.${import.meta.env.DEV ? ' Start it with: uvicorn listright.api:app' : ' Try again in a minute.'}`)
  }
}

async function request<T>(path: string, schema: z.ZodType<T>, init?: RequestInit): Promise<T> {
  const before = tokenUser(accessToken)
  let response = await send(path, init)
  if (response.status === 401 && !path.startsWith('/auth/')) {
    if (!(await refreshSession())) throw new LoginNeeded('Please log in.')
    if (tokenUser(accessToken) !== before) { // another tab logged in as someone else
      forgetSession()
      throw new LoginNeeded('You logged in as someone else in another tab. Please log in again.')
    }
    response = await send(path, init) // the access token expired (15 min): retried with a fresh one
  }
  const body: unknown = await response.json().catch(() => null)
  if (response.status === 401) throw new LoginNeeded(errorMessage(body, 401))
  if (!response.ok) throw new Error(errorMessage(body, response.status))
  if (response.status === 202) return waitForJob(Queued.parse(body).job_id, schema)
  return schema.parse(body)
}

/** The server queued the work: ask every second until the worker is done. */
async function waitForJob<T>(jobId: string, schema: z.ZodType<T>, everyMs = 1000): Promise<T> {
  for (;;) {
    await new Promise((r) => setTimeout(r, everyMs))
    const job = await request(`/jobs/${jobId}`, Job)
    switch (job.status) {
      case 'queued':
      case 'running':
        continue // queued again also means the worker is retrying after a crash
      case 'done':
        return schema.parse(job.result)
      case 'failed':
        throw new Error(job.error.message)
      default:
        return job satisfies never // a new status added to Job without handling it here won't compile
    }
  }
}

async function startSession(path: string, email: string, password: string): Promise<void> {
  const session = await request(path, Session, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  })
  accessToken = session.access_token
}

export const logIn = (email: string, password: string) => startSession('/auth/login', email, password)
export const signUp = (email: string, password: string) => startSession('/auth/register', email, password)

let refreshing: Promise<boolean> | null = null

/** Swap the refresh cookie for a new access token; false if there's no valid session.
 * Requests that expire together share one refresh: two would send the same cookie, and the
 * server treats a second use as a stolen token and ends every session. */
export function refreshSession(): Promise<boolean> {
  refreshing ??= (async () => {
    const response = await send('/auth/refresh', { method: 'POST' })
    if (!response.ok) return false
    accessToken = Session.parse(await response.json()).access_token
    return true
  })().finally(() => { refreshing = null })
  return refreshing
}

/** Ends the session on the server too; false if the server couldn't be told (the cookie may still work). */
export async function logOut(): Promise<boolean> {
  const response = await send('/auth/logout', { method: 'POST' }).catch(() => null)
  forgetSession()
  return response?.ok ?? false
}

export function forgetSession() {
  accessToken = null
}

/** The user id inside an access token (its "sub"). Only compared, never trusted: the server checks the signature. */
function tokenUser(token: string | null): string | null {
  try {
    return token ? String(JSON.parse(atob(token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/'))).sub) : null
  } catch {
    return null
  }
}

// The server either hands out a presigned URL for storage, or says uploads are off.
const UploadTicket = z.discriminatedUnion('enabled', [
  z.object({ enabled: z.literal(false) }),
  z.object({ enabled: z.literal(true), url: z.string(), key: z.string(), headers: z.record(z.string(), z.string()) }),
])

/** Photo straight to storage with a presigned URL, then analyze it by key; without storage, send it to the API. */
/** A tap after the first: label 1 = "this is part of the item", 0 = "this is not". */
export type ExtraTap = { x: number; y: number; label: 0 | 1 }
const outline = (choice?: number, more: ExtraTap[] = []) =>
  (choice === undefined ? '' : `&choice=${choice}`) +
  (more.length ? `&more=${more.map((t) => `${t.x},${t.y},${t.label}`).join(';')}` : '')

export async function analyze(photo: File, x: number, y: number, choice?: number, more: ExtraTap[] = []) {
  const type = photo.type || 'application/octet-stream'
  const ticket = await request(`/uploads?content_type=${encodeURIComponent(type)}&size=${photo.size}`, UploadTicket, { method: 'POST' })
  if (!ticket.enabled) {
    return request(`/analyze?x=${x}&y=${y}${outline(choice, more)}`, Listing, { method: 'POST', headers: { 'Content-Type': type }, body: photo })
  }
  // No Authorization header: the signature in the URL is the permission, for this one file only.
  const put = await fetch(ticket.url, { method: 'PUT', headers: ticket.headers, body: photo }).catch(() => null)
  if (!put?.ok) throw new Error("Couldn't upload the photo. Check your connection and try again.")
  return request(`/analyze?x=${x}&y=${y}${outline(choice, more)}&key=${encodeURIComponent(ticket.key)}`, Listing, { method: 'POST' })
}

/** The server's own sample photo: anyone can try it, no account or upload needed. */
export const SAMPLE_URL = `${API_URL}/sample.jpg`
export const analyzeSample = (x: number, y: number, choice?: number, more: ExtraTap[] = []) =>
  request(`/analyze?x=${x}&y=${y}${outline(choice, more)}&sample=true`, Listing, { method: 'POST' })

export const findCategories = (words: string) =>
  request(`/categories?q=${encodeURIComponent(words.slice(0, 100))}`, z.array(EbayCategory))

export const getDetails = (categoryId: string, vector: number[]) =>
  request('/details', Details, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ category_id: categoryId, vector }),
  })

export const writeListing = (categoryId: string, details: Record<string, string>, matchIds: string[], item = '') =>
  request('/write', Draft, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ category_id: categoryId, details, match_ids: matchIds, item: item.trim().slice(0, 100) }),
  })

const Saved = z.object({
  id: z.number(),
  created_at: z.string(),
  category: z.string(),
  title: z.string(),
  description: z.string(),
  final: z.record(z.string(), z.string()),
  photo: z.string().nullable(), // base64 JPEG thumbnail of the cut-out
})
export type Saved = z.infer<typeof Saved>

/** predicted = what ListRight filled in (null = it asked); final = what the seller kept. */
export const saveListing = (listing: {
  category: string
  title: string
  description: string
  predicted: Record<string, string | null>
  final: Record<string, string>
  photo_jpeg: string | null
}) =>
  request('/listings', z.object({ id: z.number() }), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(listing),
  })

export const myListings = () => request('/listings', z.array(Saved))

function errorMessage(body: unknown, status: number): string {
  const detail = z.object({ detail: z.string() }).safeParse(body)
  if (detail.success) return detail.data.detail
  return `The server answered with error ${status}.`
}

/** Where the tap landed, in the photo's own pixels (the photo is shown smaller than it really is). */
export function toPhotoPixels(
  clientX: number,
  clientY: number,
  shown: { left: number; top: number; width: number; height: number },
  natural: { width: number; height: number },
): { x: number; y: number } {
  const x = Math.round(((clientX - shown.left) / shown.width) * natural.width)
  const y = Math.round(((clientY - shown.top) / shown.height) * natural.height)
  return { x: clamp(x, 0, natural.width - 1), y: clamp(y, 0, natural.height - 1) }
}

const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n))

/** "WALL_ART" -> "Wall art" */
export const readable = (category: string) =>
  category.charAt(0) + category.slice(1).toLowerCase().replaceAll('_', ' ')

/**
 * What the similar catalog products say for one detail, as eBay values (most common first).
 * Catalog text that isn't an eBay value ("Hunter", "Pu Leather / Pvc") is ignored.
 */
export function similarSay(matches: Match[], aspect: string, values: string[]): string[] {
  const field = ({ Color: 'color', Material: 'material', Style: 'style' } as const)[aspect]
  if (!field) return []
  const byLower = new Map(values.map((v) => [v.toLowerCase(), v]))
  const counts = new Map<string, number>()
  for (const m of matches) {
    const v = byLower.get(m[field].trim().toLowerCase())
    if (v) counts.set(v, (counts.get(v) ?? 0) + 1)
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([v]) => v)
}
