import { useEffect, useRef, useState } from 'react'
import { Eraser, Send, Square } from 'lucide-react'
import { Button, Card, EmptyState, Field, InfoNote, NumberInput, Select, cx, inputClass } from '../components/ui'
import { formatNumber, t } from '../i18n'
import { getCsrfToken } from '../api'
import type { LocalModel } from '../types'
import { useAppData, useCan } from '../state'

interface Message {
  role: 'user' | 'assistant'
  content: string
}

const DEFAULT_MAX_TOKENS = 1024
const DEFAULT_TEMPERATURE = 0.7

export function PlaygroundView() {
  const { snapshot,config } = useAppData()
  const canInfer = useCan('operator')
  const ready = snapshot.slots.filter((s) => s.status === 'ready').map((s) => s.model_id)
  const options = [...new Set([...ready, ...snapshot.models.map((m) => m.id)])]
  const [model, setModel] = useState('')
  const chosen = model && options.includes(model) ? model : (options[0] ?? '')
  const active = snapshot.slots.find(s=>s.model_id===chosen)
  const local = snapshot.models.find(m=>m.id===chosen)
  const preset=active?.preset ?? config.config.model_presets[chosen] ?? config.config.default_preset
  const engine=active?.engine ?? local?.engine
  const task=engine==='whisper_cpp' || local?.onnx?.task==='transcription'?'audio/transcriptions':engine==='stable_diffusion_cpp'?'images/generations':
    engine==='onnx' || local?.metadata?.generates_audio?'audio/speech':
    preset.reranking || local?.metadata?.is_rerank_model || /rerank/i.test(chosen)?'rerank':
    preset.embeddings || local?.metadata?.is_embedding_model?'embeddings':'chat/completions'
  const [system, setSystem] = useState('')
  const [input, setInput] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [temperature, setTemperature] = useState(DEFAULT_TEMPERATURE)
  const [maxTokens, setMaxTokens] = useState(DEFAULT_MAX_TOKENS)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [stats, setStats] = useState<{ ttft: number | null; tps: number | null } | null>(null)
  const abort = useRef<AbortController | null>(null)

  const [checking,setChecking]=useState(false)
  useEffect(()=>()=>abort.current?.abort(),[])
  const send = async () => {
    const text = input.trim()
    if (!text || !chosen || busy || checking || !canInfer) return
    const history: Message[] = [...messages, { role: 'user', content: text }]
    setMessages([...history, { role: 'assistant', content: '' }])
    setInput('')
    setBusy(true)
    setError(null)
    setStats(null)
    const controller = new AbortController()
    abort.current = controller
    const started = performance.now()
    let firstToken: number | null = null
    let tokens: number | undefined
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      const csrf = getCsrfToken()
      if (csrf) headers['X-CSRF-Token'] = csrf
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers,
        credentials: 'same-origin',
        signal: controller.signal,
        body: JSON.stringify({
          model: chosen,
          stream: true,
          stream_options:{include_usage:true},
          temperature,
          max_tokens: maxTokens,
          messages: [...(system.trim() ? [{ role: 'system', content: system }] : []), ...history],
        }),
      })
      if (!res.ok || !res.body) {
        const body = await res.text()
        let message = body
        try {
          message = (JSON.parse(body) as { error?: { message?: string } }).error?.message ?? body
        } catch {
          /* plain-text error */
        }
        throw new Error(`${res.status}: ${message}`)
      }
      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        let nl: number
        while ((nl = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, nl).trim()
          buffer = buffer.slice(nl + 1)
          if (!line.startsWith('data:')) continue
          const data = line.slice(5).trim()
          if (data === '[DONE]') continue
          try {
            const frame = JSON.parse(data)
            if (frame.error) throw new Error(frame.error.message ?? String(frame.error))
            tokens = frame.usage?.completion_tokens ?? frame.timings?.predicted_n ?? tokens
            const delta = frame.choices?.[0]?.delta?.content
            if (delta) {
              firstToken ??= performance.now()
              setMessages((m) => {
                const copy = [...m]
                const last = copy[copy.length - 1]
                copy[copy.length - 1] = { ...last, content: last.content + delta }
                return copy
              })
            }
          } catch (err) {
            if (!(err instanceof SyntaxError)) throw err
          }
        }
      }
      const end = performance.now()
      setStats({
        ttft: firstToken != null ? firstToken - started : null,
        tps: firstToken != null && tokens ? tokens / Math.max(0.001, (end - firstToken) / 1000) : null,
      })
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
      abort.current = null
    }
  }

  return (
    <div className="mx-auto flex h-full max-w-[75rem] flex-col gap-[0.875rem]">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-semibold">{t('nav.playground')}</h1>
        <span className="text-xs text-text-3">{t('playground.subtitle')}</span>
      </div>
      {!canInfer && <InfoNote tone="amber">{t('playground.viewerNote')}</InfoNote>}
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-0 flex-[1_1_18rem]">
          <Field label={t('requests.model')} hint={ready.includes(chosen) ? t('playground.loadedHint') : t('playground.jitHint')}>
            <Select ariaLabel={t('requests.model')} value={chosen} disabled={busy||checking}
              onChange={v=>{setMessages([]);setModel(v);setError(null);setStats(null);setInput('')}}
              options={options.map(id=>({value:id,label:snapshot.models.find(m=>m.id===id)?.display_name ?? id}))}/>
          </Field>
        </div>
        <code className="text-xs text-text-2">/v1/{task}</code>
      </div>
      <ModelCheck key={chosen+task} model={chosen} task={task} voices={onnxVoices(local)} german={local?.onnx?.family==='tiny_voca_german'} disabled={!canInfer||busy||!chosen} setChecking={setChecking}/>
      {task==='chat/completions' && <div className="grid min-h-0 flex-1 grid-cols-1 gap-[0.875rem] lg:grid-cols-[minmax(0,1fr)_22rem]">
        <Card
          className="min-h-[26.25rem]"
          bodyClassName="flex min-h-0 flex-col p-0"
          title={t('playground.chat')}
          actions={
            <Button size="sm" variant="ghost" icon={<Eraser className="size-3.5" />} onClick={() => setMessages([])} disabled={busy || messages.length === 0}>
              {t('playground.clear')}
            </Button>
          }
        >
          <div className="min-h-0 flex-1 overflow-y-auto px-[1.125rem] py-4">
            {messages.length === 0 ? (
              <EmptyState title={t('playground.empty')}>{t('playground.emptyHint')}</EmptyState>
            ) : (
              <div className="flex flex-col gap-3">
                {messages.map((m, i) => (
                  <div key={i} className={cx('max-w-[85%] rounded-lg px-3 py-2 text-[0.8125rem] whitespace-pre-wrap', m.role === 'user' ? 'self-end bg-accent-soft text-text' : 'self-start bg-raised text-text')}>
                    {m.content || (busy && i === messages.length - 1 ? '…' : '')}
                  </div>
                ))}
              </div>
            )}
            {error && <div className="mt-3 rounded-md bg-red-soft px-3 py-2 text-xs text-red">{error}</div>}
          </div>
          <div className="flex items-end gap-2 border-t border-line-soft p-3">
            <textarea
              aria-label={t('playground.message')}
              placeholder={t('playground.placeholder')}
              value={input}
              disabled={!canInfer}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  void send()
                }
              }}
              rows={2}
              className={cx(inputClass, 'h-auto min-h-[3.25rem] w-full resize-y py-2')}
            />
            {busy ? (
              <Button variant="secondary" icon={<Square className="size-3.5" />} onClick={() => abort.current?.abort()}>
                {t('playground.stop')}
              </Button>
            ) : (
              <Button variant="primary" icon={<Send className="size-3.5" />} onClick={send} disabled={!canInfer || checking || !input.trim() || !chosen}>
                {t('playground.send')}
              </Button>
            )}
          </div>
        </Card>
        <Card title={t('playground.settings')}>
          <div className="flex flex-col gap-4">
            <Field label={t('playground.system')}>
              <textarea value={system} onChange={(e) => setSystem(e.target.value)} rows={4} className={cx(inputClass, 'h-auto w-full resize-y py-2')} />
            </Field>
            <Field label={t('playground.temperature', { value: formatNumber(temperature, 2) })}>
              <input type="range" min={0} max={2} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} className="accent-[var(--accent-fill)]" />
            </Field>
            <Field label={t('playground.maxTokens')}>
              <NumberInput value={maxTokens} min={1} max={131072} onChange={setMaxTokens} />
            </Field>
            {stats && (
              <div className="grid grid-cols-2 gap-3 border-t border-line-soft pt-3 text-xs">
                <div>
                  <div className="text-text-3">{t('requests.ttft')}</div>
                  <div className="tabular text-[0.9375rem] font-semibold">{stats.ttft != null ? `${formatNumber(stats.ttft, 0)} ${t('units.ms')}` : '–'}</div>
                </div>
                <div>
                  <div className="text-text-3">{t('requests.speed')}</div>
                  <div className="tabular text-[0.9375rem] font-semibold">{stats.tps != null ? `${formatNumber(stats.tps, 1)} ${t('units.tps')}` : '–'}</div>
                </div>
              </div>
            )}
          </div>
        </Card>
      </div>}
    </div>
  )
}

/** Suffix of an accent model's standard-German voices (the ONNX engine's naming). */
const STANDARD_VOICE_SUFFIX = '-standard'

/** Voices of an ONNX speech model as the ONNX engine offers them (accent models add standard-German ones). */
function onnxVoices(model: LocalModel | undefined): string[] {
  const onnx = model?.onnx
  if (!onnx) return []
  return onnx.accent ? [...onnx.voices, ...onnx.voices.map((v) => v + STANDARD_VOICE_SUFFIX)] : onnx.voices
}

function silence() {
  const bytes=new Uint8Array(32044)
  const view=new DataView(bytes.buffer)
  for(const [i,s] of [[0,'RIFF'],[8,'WAVEfmt '],[36,'data']] as const)bytes.set(new TextEncoder().encode(s),i)
  for(const [i,v] of [[4,32036],[16,16],[24,16000],[28,32000],[40,32000]])view.setUint32(i,v,true)
  for(const [i,v] of [[20,1],[22,1],[32,2],[34,16]])view.setUint16(i,v,true)
  return new File([bytes],'sample.wav',{type:'audio/wav'})
}

function ModelCheck({model,task,voices,german,disabled,setChecking}:{model:string;task:string;voices:string[];german:boolean;disabled:boolean;setChecking:(v:boolean)=>void}) {
  const audio=task==='audio/transcriptions',chat=task==='chat/completions',rank=task==='rerank',speech=task==='audio/speech'
  const [input,setInput]=useState('')
  const [voice,setVoice]=useState('')
  const [docs,setDocs]=useState(t('playground.examples'))
  const [file,setFile]=useState<File>()
  const [result,setResult]=useState('')
  const [image,setImage]=useState('')
  const [sound,setSound]=useState('')
  useEffect(()=>()=>{if(sound)URL.revokeObjectURL(sound)},[sound])
  const [error,setError]=useState('')
  const [request,setRequest]=useState<AbortController>()
  const current=useRef<AbortController|null>(null)
  useEffect(()=>()=>{current.current?.abort();current.current=null;setChecking(false)},[setChecking])
  async function run(sample:boolean){
    if(disabled||current.current)return
    const controller=new AbortController()
    current.current=controller
    setRequest(controller);setChecking(true);setResult('');setImage('');setSound('');setError('')
    const text=sample?t(speech&&german?'playground.sampleGerman':'playground.sample'):input.trim()
    const headers=new Headers()
    const csrf=getCsrfToken()
    if(csrf)headers.set('X-CSRF-Token',csrf)
    const start=performance.now()
    const timer=setTimeout(()=>controller.abort(),180000)
    try{
      let body:BodyInit
      if(audio){
        const form=new FormData()
        form.set('model',model);form.set('file',sample?silence():file!);form.set('response_format','verbose_json')
        body=form
      }else{
        headers.set('Content-Type','application/json')
        const args=chat?{messages:[{role:'user',content:text}],max_tokens:16}:
          rank?{query:text,documents:(sample?t('playground.examples'):docs).split('\n').filter(d=>d.trim())}:
          speech?{input:text,...(voice?{voice}:{})}:task==='embeddings'?{input:text}:{prompt:text,size:sample?'256x256':'512x512',n:1,response_format:'b64_json'}
        body=JSON.stringify({model,...args})
      }
      const response=await fetch('/v1/'+task,{method:'POST',body,headers,signal:controller.signal})
      if(speech&&response.ok){
        const clip=await response.blob()
        if(!clip.size)throw new Error(t('playground.noResult'))
        setSound(URL.createObjectURL(clip))
        setResult('HTTP '+response.status+' · '+Math.round(performance.now()-start)+' ms')
        return
      }
      const data=await response.json()
      if(!response.ok||data.error) throw new Error(data.error?.message??String(data.error??response.status))
      const first=data.data?.[0]
      const output=audio?data.text:chat?data.choices?.[0]?.message:rank?data.results:
        task==='embeddings'?first?.embedding:first?.b64_json
      if(output==null || (Array.isArray(output)&&!output.length))throw new Error(t('playground.noResult'))
      const pic=task==='images/generations'
      if(pic)setImage('data:image/png;base64,'+output)
      const detail=pic?'':task==='embeddings'?output.length+' · '+JSON.stringify(output.slice(0,12)):JSON.stringify(output,null,2)
      setResult('HTTP '+response.status+' · '+Math.round(performance.now()-start)+' ms\n'+detail)
    }catch(e){setError(String(e))}
    finally{clearTimeout(timer);if(current.current===controller){current.current=null;setRequest(undefined);setChecking(false)}}
  }
  return <div className="flex flex-col gap-2">
    {!chat && (audio?<Field label={t('playground.audio')}><input type="file" accept="audio/*" className="w-full text-xs" onChange={e=>setFile(e.target.files?.[0])}/></Field>:
      <Field label={rank?t('playground.query'):speech?t('playground.speechText'):t('playground.prompt')}><textarea className={cx(inputClass,'h-auto w-full')} value={input} onChange={e=>setInput(e.target.value)}/></Field>)}
    {speech&&voices.length>0&&<Field label={t('playground.voice')}><Select className="max-w-xs" ariaLabel={t('playground.voice')} value={voice} onChange={setVoice}
      options={[{value:'',label:t('playground.voiceDefault')},...voices.map(v=>({value:v,label:v}))]}/></Field>}
    {rank&&<Field label={t('playground.candidates')}><textarea className={cx(inputClass,'h-auto w-full')} rows={4} value={docs} onChange={e=>setDocs(e.target.value)}/></Field>}
    <div className="flex flex-wrap items-center gap-2">
      {request?<Button onClick={()=>request.abort()}>{t('playground.stop')}</Button>:<>
        {!chat&&<Button variant="primary" disabled={disabled||(audio?!file:!input.trim())||(rank&&!docs.trim())} onClick={()=>run(false)}>{t('playground.send')}</Button>}
        <Button size="sm" disabled={disabled} onClick={()=>run(true)}>{t('playground.check')}</Button>
      </>}
      <span className="max-w-full text-xs text-text-3">{t(speech?'playground.checkHintSpeech':'playground.checkHint')}</span>
    </div>
    {error&&<p role="alert" className="text-sm text-red [overflow-wrap:anywhere]">{error}</p>}
    {result&&<pre className="max-h-64 overflow-auto rounded-lg bg-raised p-3 text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{result}</pre>}
    {image&&<img className="max-w-full self-start rounded-lg" src={image} alt={t('playground.result')}/>}
    {sound&&<audio className="w-full max-w-[32rem]" controls autoPlay src={sound} aria-label={t('playground.result')}/>}
  </div>
}
