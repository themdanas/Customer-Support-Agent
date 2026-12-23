import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowUp, BadgeCheck, ChevronDown, ChevronRight, ClipboardList, Headphones, Inbox,
  KeyRound, LockKeyhole, MessageSquare, PackageCheck, Paperclip, Plus, RefreshCw,
  ShieldCheck, ImagePlus, X,
} from 'lucide-react'
import './style.css'

const apiBase = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '')
const keyHelpUrl = 'https://github.com/themdanas/Customer-Support-Agent#try-the-live-demo'
const samples = [
  { name: 'Track an order', detail: 'Check the status of a delivered order', icon: PackageCheck,
    prompt: 'Where is my order a0000000-0000-4000-8000-000000000001?' },
  { name: 'Report damage', detail: 'Attach a photo for the agent to inspect', icon: ImagePlus,
    prompt: 'My order a0000000-0000-4000-8000-000000000001 arrived damaged.' },
  { name: 'Request a refund', detail: 'A $90 refund that needs supervisor review', icon: ClipboardList,
    prompt: 'Please refund $90 for order a0000000-0000-4000-8000-000000000002.' },
]
const nodeNames = {
  router: 'Route request', retrieval: 'Retrieve context', reasoner: 'Decide next step',
  action: 'Run action', human_approval: 'Supervisor review', response_builder: 'Build reply',
}
const statuses = {
  in_progress: 'In progress', pending_approval: 'Pending review', resolved: 'Resolved', escalated: 'Escalated',
}

async function request(path, { key, body, signal } = {}) {
  const headers = key ? { 'X-API-Key': key } : {}
  if (body && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(body)
  }
  const response = await fetch(`${apiBase}${path}`, { headers, body, signal, method: body ? 'POST' : 'GET' })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    const error = new Error(typeof payload?.detail === 'string' ? payload.detail : 'The service is unavailable. Please try again.')
    error.status = response.status
    throw error
  }
  return response.json()
}

const formatMoney = amount => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(amount)
const formatTime = ms => ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(1)} ms`

function StatusPill({ status }) {
  const tone = { pending_approval: 'warning', escalated: 'warning', resolved: 'success' }[status] || ''
  return <span className={`pill ${tone}`}><i />{statuses[status] || 'Ready'}</span>
}

function AccessForm({ onSubmit, onCancel, error }) {
  const [draft, setDraft] = useState('')
  return <form className="access" onSubmit={event => { event.preventDefault(); onSubmit(draft.trim()) }}>
    <span className="access-icon"><KeyRound size={20} /></span>
    <h3>Enter a customer key to start</h3>
    <p>The key signs you in to a sample customer account. <a href={keyHelpUrl} target="_blank" rel="noreferrer">Get the demo key</a></p>
    {error && <p className="error" role="alert">{error}</p>}
    <label htmlFor="customer-key">Customer API key</label>
    <input id="customer-key" type="password" autoComplete="off" required value={draft}
      onChange={event => setDraft(event.target.value)} />
    <div className="access-actions">
      {onCancel && <button className="button secondary" type="button" onClick={onCancel}>Cancel</button>}
      <button className="button primary" disabled={!draft.trim()}>Continue</button>
    </div>
  </form>
}

function Welcome({ onPick }) {
  return <div className="welcome">
    <h3>How can we help?</h3>
    <p>Choose a sample request to fill in the message, or write your own.</p>
    <div className="samples">{samples.map(({ name, detail, icon: Icon, prompt }) =>
      <button className="sample" key={name} type="button" onClick={() => onPick(prompt)}>
        <Icon size={18} className="sample-icon" />
        <span className="sample-text"><strong>{name}</strong><span>{detail}</span></span>
        <ChevronRight size={16} className="chevron" aria-hidden="true" />
      </button>)}</div>
  </div>
}

function Chat({ messages, result, draft, setDraft, image, setImage, onSend, busy, error, onRefresh, onReview, onReset, access, inputRef }) {
  const fileInput = useRef(null)
  const log = useRef(null)
  const [fileError, setFileError] = useState('')
  const [dragging, setDragging] = useState(false)
  const pending = result?.status === 'pending_approval'
  const locked = pending || busy
  useEffect(() => { log.current?.scrollTo({ top: log.current.scrollHeight }) }, [messages, busy])
  useEffect(() => {
    const input = inputRef.current
    if (!input) return
    input.style.height = 'auto'
    input.style.height = `${input.scrollHeight}px`
  }, [draft, access])

  function attach(file) {
    if (!file || locked || access) return
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      setFileError('Choose a JPEG, PNG, or WebP image.')
    } else if (file.size > 4 * 1024 * 1024) {
      setFileError('Choose an image up to 4 MiB.')
    } else {
      setImage(file)
      setFileError('')
    }
  }

  return <section className="chat panel" aria-label="Customer conversation">
    <div className="chat-heading">
      <h2>Support agent</h2>
      <StatusPill status={result?.status} />
      <button className="button secondary" type="button" disabled={busy || (!messages.length && !draft && !image)} onClick={() => { setFileError(''); onReset() }}>
        <Plus size={16} /> New conversation</button>
    </div>
    <div className="messages" ref={log} role="log" aria-label="Messages">
      {access || (!messages.length && <Welcome onPick={prompt => { setDraft(prompt); inputRef.current?.focus() }} />)}
      {!access && messages.map((message, index) => <div className={`message ${message.role}`} key={index}>
        {message.role === 'assistant' && <span className="message-avatar"><Headphones size={15} /></span>}
        <p><span className="sr-only">{message.role === 'assistant' ? 'Support agent: ' : 'You: '}</span>
          {message.text}{message.file && <span className="file-line"><Paperclip size={14} />{message.file}</span>}</p>
      </div>)}
      {busy && <div className="message assistant" role="status">
        <span className="message-avatar"><Headphones size={15} /></span>
        <p className="typing"><span className="sr-only">The support agent is replying</span><i /><i /><i /></p>
      </div>}
    </div>
    {pending && !access && <div className="review-banner"><ShieldCheck size={18} />
      <span>Paused until a supervisor decides. This page updates on its own.</span>
      <div><button className="text-button" onClick={onRefresh} type="button">Check now</button>
        <button className="text-button" onClick={onReview} type="button">Open review queue</button></div></div>}
    {!access && <div className={`composer-area ${dragging ? 'dragging' : ''}`}
      onDragOver={event => { event.preventDefault(); if (!locked) setDragging(true) }}
      onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }}
      onDrop={event => { event.preventDefault(); setDragging(false); attach(event.dataTransfer.files[0]) }}>
      {(error || fileError) && <p className="error" role="alert">{error || fileError}</p>}
      <form className="composer" onSubmit={event => { event.preventDefault(); onSend() }}>
        {image && <div className="attachment"><Paperclip size={14} /><span>{image.name}</span>
          <button aria-label="Remove attachment" type="button" onClick={() => setImage(null)}><X size={14} /></button></div>}
        <textarea aria-label="Your message" ref={inputRef} rows={1} maxLength={4000} value={draft}
          placeholder={pending ? 'Conversation paused for review' : 'Ask about an order…'}
          disabled={locked} onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault(); onSend()
            }
          }} />
        <div className="composer-tools">
          <input type="file" accept="image/jpeg,image/png,image/webp" ref={fileInput} hidden onChange={event => {
            attach(event.target.files[0]); event.target.value = ''
          }} />
          <button className="attach-button" title="JPEG, PNG or WebP, up to 4 MiB" type="button"
            disabled={locked} onClick={() => fileInput.current.click()}><Paperclip size={16} /> Attach photo</button>
          <button className="send" type="submit" aria-label="Send message" disabled={locked || (!draft.trim() && !image)}>
            <ArrowUp size={18} />
          </button>
        </div>
      </form>
    </div>}
  </section>
}

function Inspector({ result, canChangeKey, onChangeKey, busy }) {
  const [expanded, setExpanded] = useState(true)
  const steps = result?.trace ?? []
  const order = result?.order_context
  const total = steps.reduce((sum, step) => sum + step.latency_ms, 0)
  return <aside className="inspector panel" aria-label="Conversation details">
    <section>
      <h3>Order</h3>
      {order ? <dl>
        <div><dt>Status</dt><dd className="capitalize">{order.status}</dd></div>
        <div><dt>Total</dt><dd>{formatMoney(order.total_amount)}</dd></div>
        <div className="stacked"><dt>Order ID</dt><dd><code>{order.order_id}</code></dd></div>
      </dl> : <p>Details appear here once the agent verifies an order.</p>}
    </section>
    <section>
      <h3><button type="button" className="trace-toggle" aria-expanded={expanded} aria-controls="trace-details" onClick={() => setExpanded(value => !value)}>
        Execution trace <ChevronDown className={expanded ? 'chevron' : 'chevron closed'} size={16} />
      </button></h3>
      {expanded && <div id="trace-details">
        {steps.length ? <><ol className="trace">{steps.map((step, index) => <li key={index}>
          <span>{nodeNames[step.node_name] || step.node_name}</span><time>{formatTime(step.latency_ms)}</time>
        </li>)}</ol>
          <div className="trace-total"><span>Total, latest turn</span><time>{formatTime(total)}</time></div></>
          : <p>Each step the agent takes is listed here with its timing.</p>}
      </div>}
    </section>
    <section className="demo-note">
      <p>Orders are synthetic and transactions are simulated.</p>
      {canChangeKey && <button className="text-button" type="button" disabled={busy} onClick={onChangeKey}>Change customer key</button>}
    </section>
  </aside>
}

function Supervisor({ onReviewed, visible }) {
  const [key, setKey] = useState('')
  const [activeKey, setActiveKey] = useState('')
  const [cases, setCases] = useState([])
  const [notes, setNotes] = useState({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [outcome, setOutcome] = useState('')
  const pendingRequest = useRef(false)

  async function run(operation) {
    if (pendingRequest.current) return
    pendingRequest.current = true
    setBusy(true)
    setError('')
    try { await operation() } catch (reason) {
      setError(reason.message)
    } finally { pendingRequest.current = false; setBusy(false) }
  }

  function load(credential) {
    run(async () => {
      const queue = await request('/api/v1/escalations', { key: credential })
      setCases(queue)
      setActiveKey(credential)
      setKey('')
    })
  }

  useEffect(() => {
    if (!visible || !activeKey) return
    const timer = setInterval(() => load(activeKey), 15000)
    return () => clearInterval(timer)
  }, [visible, activeKey])

  function resolve(item, approved) {
    run(async () => {
      const result = await request(`/api/v1/escalations/${encodeURIComponent(item.conversation_id)}/resolve`, {
        key: activeKey, body: { case_id: item.case_id, approved, notes: notes[item.case_id] || '' },
      })
      setOutcome(result.approved ? 'Case approved.' : 'Case rejected.')
      setCases(queue => queue.filter(entry => entry.case_id !== item.case_id))
      onReviewed(item.conversation_id)
    })
  }

  return <section className="panel supervisor" aria-label="Supervisor case queue">
    <div className="supervisor-header">
      <div><h2>Review queue</h2><p>{activeKey
        ? `${cases.length} ${cases.length === 1 ? 'case' : 'cases'} waiting for a decision`
        : 'Approve or reject requests the agent can’t settle on its own.'}</p></div>
      {activeKey && <div className="supervisor-tools">
        <button className="button secondary" onClick={() => load(activeKey)} disabled={busy}><RefreshCw size={16} /> Refresh</button>
        <button className="button secondary" disabled={busy}
          onClick={() => { setActiveKey(''); setCases([]); setNotes({}); setOutcome(''); setError('') }}><LockKeyhole size={16} /> Lock</button>
      </div>}
    </div>
    {error && <p className="error" role="alert">{error}</p>}
    {outcome && <p className="outcome" role="status"><BadgeCheck size={18} /> {outcome}</p>}
    {!activeKey ? <form className="access" onSubmit={event => { event.preventDefault(); load(key.trim()) }}>
      <span className="access-icon"><LockKeyhole size={20} /></span>
      <h3>Unlock the review queue</h3>
      <p>Supervisor access uses a separate key from the customer account.</p>
      <label htmlFor="supervisor-key">Supervisor API key</label>
      <input id="supervisor-key" type="password" value={key} onChange={event => setKey(event.target.value)} autoComplete="off" required />
      <div className="access-actions"><button className="button primary" disabled={busy || !key.trim()}>Unlock</button></div>
    </form> : <>
      {cases.length === 0 && <div className="empty-queue"><Inbox size={22} /><h3>Nothing to review</h3>
        <p>New cases appear here automatically. To create one, send the sample refund request from the Customer tab.</p></div>}
      {cases.map(item => <article className="case" key={item.case_id}>
        <div className="case-heading"><h3>{item.reason}</h3><StatusPill status="pending_approval" /></div>
        <dl>
          <div><dt>Case</dt><dd><code>{item.case_id.slice(0, 8)}</code></dd></div>
          {item.order_id && <div><dt>Order ID</dt><dd><code>{item.order_id}</code></dd></div>}
          {item.created_at && <div><dt>Opened</dt><dd>{new Date(item.created_at).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}</dd></div>}
        </dl>
        <label htmlFor={item.case_id}>Internal notes <span>(optional)</span></label>
        <textarea id={item.case_id} rows={2} maxLength={2000} value={notes[item.case_id] ?? ''}
          onChange={event => setNotes(current => ({ ...current, [item.case_id]: event.target.value }))} />
        <div className="case-actions"><button className="button danger" disabled={busy} onClick={() => resolve(item, false)}>Reject</button>
          <button className="button primary" disabled={busy} onClick={() => resolve(item, true)}>Approve</button></div>
      </article>)}
    </>}
  </section>
}

function App() {
  const [view, setView] = useState('customer')
  const [health, setHealth] = useState('Checking service')
  const [customerKey, setCustomerKey] = useState(import.meta.env.VITE_DEMO_CUSTOMER_KEY || '')
  const [changingKey, setChangingKey] = useState(false)
  const [messages, setMessages] = useState([])
  const [result, setResult] = useState(null)
  const [draft, setDraft] = useState('')
  const [image, setImage] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef(null)
  const sendLock = useRef(false)
  const generation = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    const check = () => request('/health', { signal: controller.signal })
      .then(() => setHealth('Service online'))
      .catch(reason => { if (reason.name !== 'AbortError') setHealth('Service unavailable') })
    check()
    const timer = setInterval(check, 15000)
    return () => { controller.abort(); clearInterval(timer) }
  }, [])

  useEffect(() => {
    if (result?.status !== 'pending_approval') return
    const timer = setInterval(() => refresh(result.conversation_id, true), 5000)
    return () => clearInterval(timer)
  }, [result?.conversation_id, result?.status, customerKey])

  function reset() {
    generation.current += 1
    setMessages([]); setResult(null); setDraft(''); setImage(null); setError('')
  }

  async function refresh(id = result?.conversation_id, quiet = false) {
    if (!id || sendLock.current) return
    sendLock.current = true
    const currentGeneration = generation.current
    try {
      const data = await request(`/api/v1/chat/${encodeURIComponent(id)}`, { key: customerKey })
      if (generation.current !== currentGeneration) return
      if (data.status !== 'pending_approval') {
        setResult(data)
        setMessages(current => current.at(-1)?.text === data.final_response
          ? current : [...current, { role: 'assistant', text: data.final_response }])
      }
      setError('')
    } catch (reason) {
      if (!quiet && generation.current === currentGeneration) setError(reason.message)
    } finally { sendLock.current = false }
  }

  async function send() {
    if (sendLock.current || result?.status === 'pending_approval' || (!draft.trim() && !image)) return
    sendLock.current = true
    setBusy(true)
    setError('')
    const message = draft.trim() || 'Here is a photo of the damaged item.'
    const fields = { message, ...(result?.conversation_id ? { conversation_id: result.conversation_id } : {}) }
    const previous = { messages, draft, image }
    let body = fields
    if (image) {
      body = new FormData()
      Object.entries(fields).forEach(([name, value]) => body.append(name, value))
      body.append('image', image)
    }
    setMessages(current => [...current, { role: 'user', text: message, file: image?.name }])
    setDraft('')
    setImage(null)
    try {
      const data = await request('/api/v1/chat', { key: customerKey, body })
      setMessages(current => [...current, { role: 'assistant', text: data.final_response }])
      setResult(data)
    } catch (reason) {
      // Put the unsent message back in the composer so it can be retried.
      setMessages(previous.messages)
      setDraft(previous.draft)
      setImage(previous.image)
      if (reason.status === 401) {
        setCustomerKey('')
        setError('That key wasn’t accepted. Check it and try again.')
      } else {
        setError(reason.message)
      }
    } finally { sendLock.current = false; setBusy(false) }
  }

  function applyKey(key) {
    // Keep an unsent draft when retrying a rejected key; a new account starts a new conversation.
    if (customerKey || messages.length) reset()
    setCustomerKey(key)
    setChangingKey(false)
    setError('')
  }

  const access = (!customerKey || changingKey) && <AccessForm onSubmit={applyKey} error={error}
    onCancel={customerKey ? () => setChangingKey(false) : undefined} />

  return <div className="shell">
    <header className="header">
      <div className="brand"><Headphones size={20} /><h1>Relay</h1></div>
      <nav aria-label="Workspace views">
        <button aria-pressed={view === 'customer'} onClick={() => setView('customer')}><MessageSquare size={16} /> Customer</button>
        <button aria-pressed={view === 'supervisor'} onClick={() => setView('supervisor')}><ShieldCheck size={16} /> Supervisor</button>
      </nav>
      <div className={`health ${{ 'Service online': 'online', 'Service unavailable': 'offline' }[health] || ''}`} role="status"><i />{health}</div>
    </header>
    <main>
      <div className="workspace" hidden={view !== 'customer'}>
        <Chat messages={messages} result={result} draft={draft} setDraft={setDraft} image={image} setImage={setImage}
          onSend={send} busy={busy} error={error} onRefresh={() => refresh()} onReview={() => setView('supervisor')}
          onReset={reset} access={access} inputRef={inputRef} />
        <Inspector result={result} busy={busy} canChangeKey={Boolean(customerKey) && !changingKey}
          onChangeKey={() => { setError(''); setChangingKey(true) }} />
      </div>
      <div hidden={view !== 'supervisor'}><Supervisor visible={view === 'supervisor'} onReviewed={id => {
        if (result?.conversation_id === id) refresh(id, true)
      }} /></div>
    </main>
  </div>
}

createRoot(document.getElementById('root')).render(<App />)
