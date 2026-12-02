import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity, BadgeCheck, Box, ChevronDown, ChevronRight, CircleHelp, ClipboardList,
  Headphones, ImagePlus, LockKeyhole, MessageSquare, PackageCheck, Plus,
  RefreshCw, Send, ShieldCheck, X,
} from 'lucide-react'
import './style.css'

const apiBase = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '')
const samples = [
  { name: 'Track an order', detail: 'Delivered order', icon: PackageCheck,
    prompt: 'Where is my order a0000000-0000-4000-8000-000000000001?' },
  { name: 'Report damage', detail: 'Add a photo', icon: ImagePlus,
    prompt: 'My order a0000000-0000-4000-8000-000000000001 arrived damaged.' },
  { name: 'Request a refund', detail: 'Requires supervisor review', icon: ClipboardList,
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
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'The service is unavailable. Please try again.')
  }
  return response.json()
}

function Logo() {
  return <div className="brand"><span className="brand-icon"><Headphones size={22} /></span><div><strong>Relay</strong><span>Support desk</span></div></div>
}

function SampleCards({ onPick, disabled }) {
  return <div className="samples">
    <h3>Try a sample request</h3>
    {samples.map(({ name, detail, icon: Icon, prompt }) =>
      <button className="sample" key={name} type="button" disabled={disabled} onClick={() => onPick(prompt)}>
        <span className="sample-icon"><Icon size={18} /></span>
        <span className="sample-text"><strong>{name}</strong><span>{detail}</span></span>
        <ChevronRight size={15} className="chevron" aria-hidden="true" />
      </button>)}
  </div>
}

function Chat({ messages, result, draft, setDraft, image, setImage, onSend, busy, error, onRefresh, inputRef }) {
  const fileInput = useRef(null)
  const bottom = useRef(null)
  const [fileError, setFileError] = useState('')
  const [dragging, setDragging] = useState(false)
  const pending = result?.status === 'pending_approval'
  useEffect(() => { bottom.current?.scrollIntoView({ block: 'nearest' }) }, [messages, busy])

  function attach(file) {
    if (!file || pending || busy) return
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
      <div className="avatar"><Headphones size={19} /></div>
      <div><h2>Support agent</h2><p>Customer conversation</p></div>
      <span className={`pill ${pending ? 'warning' : ''}`}><i />{statuses[result?.status] || 'Ready'}</span>
    </div>
    <div className="messages" role="log" aria-label="Messages">
      <div className="conversation-date">SESSION STARTED</div>
      <div className="message assistant"><span className="message-avatar"><Headphones size={17} /></span>
        <div><span className="message-label">Support agent</span>
          <p>Hi there. I can help track an order, review a damaged item, or start a refund. What can I help you with today?</p>
        </div>
      </div>
      {messages.map((message, index) => <div className={`message ${message.role}`} key={index}>
        {message.role === 'assistant' && <span className="message-avatar"><Headphones size={17} /></span>}
        <div><span className="message-label">{message.role === 'assistant' ? 'Support agent' : 'You'}</span>
          <p>{message.text}{message.file && <span className="file-line"><ImagePlus size={14} />{message.file}</span>}</p>
        </div>
      </div>)}
      {busy && <div className="activity-note" role="status">Waiting for the support agent…</div>}
      <div ref={bottom} />
    </div>
    {pending && <div className="review-banner"><ShieldCheck size={18} /><span>Waiting for a supervisor decision</span>
      <button onClick={onRefresh} type="button"><RefreshCw size={14} /> Check status</button></div>}
    <div className={`composer-area ${dragging ? 'dragging' : ''}`}
      onDragOver={event => { event.preventDefault(); if (!pending && !busy) setDragging(true) }}
      onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }}
      onDrop={event => { event.preventDefault(); setDragging(false); attach(event.dataTransfer.files[0]) }}>
      {(error || fileError) && <p className="error" role="alert">{error || fileError}</p>}
      {image && <div className="attachment"><ImagePlus size={16} /><span>{image.name}</span>
        <button aria-label="Remove attachment" type="button" disabled={busy} onClick={() => setImage(null)}><X size={15} /></button></div>}
      <form className="composer" onSubmit={event => { event.preventDefault(); onSend() }}>
        <input type="file" accept="image/jpeg,image/png,image/webp" ref={fileInput} hidden onChange={event => {
          attach(event.target.files[0]); event.target.value = ''
        }} />
        <button className="attach-button" title="Attach photo" aria-label="Attach photo" type="button"
          disabled={pending || busy} onClick={() => fileInput.current.click()}><ImagePlus size={20} /></button>
        <textarea aria-label="Your message" ref={inputRef} rows={1} maxLength={4000} value={draft}
          placeholder={pending ? 'Conversation paused for review' : 'Ask about an order…'}
          disabled={pending || busy} onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault(); onSend()
            }
          }} />
        <button className="button primary send" type="submit" disabled={pending || busy || (!draft.trim() && !image)}>
          <Send size={16} /> Send
        </button>
      </form>
      <p className="composer-hint">JPEG, PNG or WebP photos up to 4 MiB</p>
    </div>
  </section>
}

function Inspector({ result }) {
  const [expanded, setExpanded] = useState(true)
  const steps = result?.trace ?? []
  const order = result?.order_context
  return <aside className="inspector" aria-label="Conversation details">
    <section className="panel trace">
      <button type="button" className="trace-toggle" aria-expanded={expanded} aria-controls="trace-details" onClick={() => setExpanded(value => !value)}>
        <span className="sample-icon"><Activity size={19} /></span>
        <span><strong>Execution trace</strong><small>Latest turn</small></span>
        <ChevronDown className={expanded ? 'chevron' : 'chevron closed'} size={17} />
      </button>
      {expanded && <div id="trace-details" className="trace-body">
        {steps.length ? <ol>{steps.map((step, index) => <li key={index}>
          <span className="trace-dot" /><span>{nodeNames[step.node_name] || step.node_name}</span>
          <time>{step.latency_ms.toFixed(1)} ms</time>
        </li>)}</ol> : <div className="trace-empty">
          <Activity size={24} /><p>Send a message to see how the agent handles it.</p>
        </div>}
      </div>}
    </section>
    <section className="panel order-card">
      <div className="section-icon"><Box size={18} /></div>
      <h3>Order context</h3>
      {order ? <><div className="order-line"><span>Status</span><strong>{order.status}</strong></div>
        <div className="order-line"><span>Total</span><strong>{new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(order.total_amount)}</strong></div>
        <code>{order.order_id}</code></> : <p>Order details appear once an order is verified.</p>}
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
      <div><h2>Review queue</h2><p>Decide requests that need a supervisor.</p></div>
      {activeKey && <button className="button secondary" onClick={() => load(activeKey)} disabled={busy}><RefreshCw size={16} /> Refresh</button>}
    </div>
    {error && <p className="error" role="alert">{error}</p>}
    {outcome && <p className="outcome" role="status"><BadgeCheck size={18} /> {outcome}</p>}
    {!activeKey ? <form className="unlock" onSubmit={event => { event.preventDefault(); load(key.trim()) }}>
      <span className="section-icon"><LockKeyhole size={23} /></span>
      <h3>Supervisor access</h3>
      <label htmlFor="supervisor-key">Supervisor API key</label>
      <input id="supervisor-key" type="password" value={key} onChange={event => setKey(event.target.value)} autoComplete="off" required />
      <button className="button primary" disabled={busy || !key.trim()}>Open review queue</button>
    </form> : <>
      <div className="queue-bar"><span>{cases.length} pending {cases.length === 1 ? 'case' : 'cases'}</span><button className="text-button" disabled={busy}
        onClick={() => { setActiveKey(''); setCases([]); setNotes({}); setOutcome(''); setError('') }}>Lock queue</button></div>
      {cases.length === 0 && <p className="empty-queue">No cases are waiting for review.</p>}
      {cases.map(item => <article className="case" key={item.case_id}>
        <div className="case-heading"><h3>Case {item.case_id.slice(0, 8)}</h3><span className="pill warning"><i />Pending review</span></div>
        <p>{item.reason}</p>
        {item.order_id && <p className="case-order">Order <code>{item.order_id}</code></p>}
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
  const [showSettings, setShowSettings] = useState(false)
  const [keyDraft, setKeyDraft] = useState('')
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
    if (!customerKey) {
      setShowSettings(true)
      setError('Enter a customer API key to start a conversation.')
      return
    }
    sendLock.current = true
    setBusy(true)
    setError('')
    const message = draft.trim() || 'Here is a photo of the damaged item.'
    const fields = { message, ...(result?.conversation_id ? { conversation_id: result.conversation_id } : {}) }
    let body = fields
    if (image) {
      body = new FormData()
      Object.entries(fields).forEach(([name, value]) => body.append(name, value))
      body.append('image', image)
    }
    try {
      const data = await request('/api/v1/chat', { key: customerKey, body })
      setMessages(current => [...current, { role: 'user', text: message, file: image?.name },
        { role: 'assistant', text: data.final_response }])
      setResult(data)
      setDraft('')
      setImage(null)
    } catch (reason) {
      setError(reason.message)
    } finally { sendLock.current = false; setBusy(false) }
  }

  return <div className="shell">
    <header className="header"><div className="header-inner"><Logo />
      <nav aria-label="Workspace views">
        <button aria-pressed={view === 'customer'} onClick={() => setView('customer')}><MessageSquare size={17} /> Customer</button>
        <button aria-pressed={view === 'supervisor'} onClick={() => setView('supervisor')}><ShieldCheck size={18} /> Supervisor</button>
      </nav>
      <div className={`health ${health === 'Service online' ? 'online' : ''}`} role="status"><i />{health}</div>
    </div></header>

    <main>
      <div className="page-heading"><div><h1>{view === 'customer' ? 'Customer support' : 'Supervisor workspace'}</h1>
        <p>{view === 'customer' ? 'Track an order, report damage, or request a refund.' : 'Review and resolve escalated customer requests.'}</p></div>
        {view === 'customer' && <button className="button secondary" disabled={busy} onClick={reset}><Plus size={18} /> New conversation</button>}
      </div>
      <div className="workspace" hidden={view !== 'customer'}>
        <aside className="left-rail"><SampleCards disabled={busy || result?.status === 'pending_approval'}
          onPick={prompt => { setDraft(prompt); inputRef.current?.focus() }} />
          <div className="demo-note"><CircleHelp size={18} /><p>Local demo with synthetic orders and simulated transactions.</p></div>
          <button className="text-button settings-button" type="button" onClick={() => setShowSettings(value => !value)} aria-expanded={showSettings}>
            <LockKeyhole size={15} /> Customer access
          </button>
          {showSettings && <form className="settings" onSubmit={event => {
            event.preventDefault(); setCustomerKey(keyDraft.trim()); setKeyDraft(''); setShowSettings(false); reset()
          }}><label htmlFor="customer-key">Customer API key</label>
            <input id="customer-key" type="password" autoComplete="off" required value={keyDraft}
              onChange={event => setKeyDraft(event.target.value)} />
            <button className="button secondary" disabled={busy}>Use key</button></form>}
        </aside>
        <Chat messages={messages} result={result} draft={draft} setDraft={setDraft} image={image} setImage={setImage}
          onSend={send} busy={busy} error={error} onRefresh={() => refresh()} inputRef={inputRef} />
        <Inspector result={result} />
      </div>
      <div hidden={view !== 'supervisor'}><Supervisor visible={view === 'supervisor'} onReviewed={id => {
        if (result?.conversation_id === id) refresh(id, true)
      }} /></div>
    </main>
  </div>
}

createRoot(document.getElementById('root')).render(<App />)
