import { useMutation, useQuery } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { logIn, myListings, readable, signUp } from './api'

/** Log in or create an account. Passwords: 8+ characters (the server checks the same). */
export function LoginForm({ onDone }: { onDone: () => void }) {
  const [mode, setMode] = useState<'login' | 'signup'>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const submit = useMutation({
    mutationFn: () => (mode === 'login' ? logIn : signUp)(email, password),
    onSuccess: onDone,
  })

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    submit.mutate()
  }

  const action = mode === 'login' ? 'Log in' : 'Create account'
  return (
    <form className="login" onSubmit={onSubmit}>
      <h2>{action}</h2>
      <label>
        Email
        <input type="email" autoComplete="email" required maxLength={254} value={email}
          onChange={(e) => setEmail(e.target.value)} />
      </label>
      <label>
        Password
        <input type="password" required minLength={8} maxLength={72} value={password}
          autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
          onChange={(e) => setPassword(e.target.value)} />
      </label>
      <button type="submit" className="primary" disabled={submit.isPending}>{submit.isPending ? `${action}…` : action}</button>
      {submit.isError && <p className="error" role="alert">{submit.error.message}</p>}
      <button type="button" className="link" onClick={() => { setMode(mode === 'login' ? 'signup' : 'login'); submit.reset() }}>
        {mode === 'login' ? 'New here? Create an account' : 'Have an account? Log in'}
      </button>
    </form>
  )
}

export function MyListings({ onError }: { onError: (e: Error) => void }) {
  const listings = useQuery({ queryKey: ['listings'], queryFn: myListings, retry: false })
  if (listings.isError) onError(listings.error)
  if (listings.isPending) return <p className="status" role="status">Loading your listings…</p>
  if (listings.isError) return <p className="error" role="alert">{listings.error.message}</p>
  if (listings.data.length === 0) return <p className="status">No saved listings yet. Write one and press Save listing.</p>
  return (
    <ol className="saved">
      {listings.data.map((l) => (
        <li key={l.id}>
          {l.photo && <img src={`data:image/jpeg;base64,${l.photo}`} alt={l.title} />}
          <div>
          <h3>{l.title}</h3>
          <p className="hint">{readable(l.category)}, saved {new Date(l.created_at).toLocaleDateString()}</p>
          <p>{l.description}</p>
          {Object.keys(l.final).length > 0 && (
            <dl className="saved-details">
              {Object.entries(l.final).map(([a, v]) => (
                <div key={a}><dt>{a}</dt><dd>{a === 'Category' ? readable(v) : v}</dd></div>
              ))}
            </dl>
          )}
          </div>
        </li>
      ))}
    </ol>
  )
}
