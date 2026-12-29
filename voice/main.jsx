import React, {useState, useRef} from 'react'
import {createRoot} from 'react-dom/client'
import './style.css'

function App(){
  const [phase,setPhase]=useState('idle'), [text,setText]=useState('')
  const [results,setResults]=useState([]), [error,setError]=useState('')
  const recording=useRef(null), meter=useRef(null)
  const listening=phase==='listening', busy=phase!=='idle'
  async function submit(body,voice=false){
    setPhase('thinking');setError('');setResults([])
    try{
      const res=await fetch(voice?'/speech':'/predict',{method:'POST',body:voice?body:JSON.stringify(body),
        headers:{'Content-Type':voice?'application/octet-stream':'application/json'}})
      if(res.status===400 || res.status===429) throw Error((await res.json()).error)
      if(!res.ok) throw Error('Prediction failed. Try again shortly.')
      const data=await res.json()
      setText(data.text);setResults(data.results)
    }catch(e){setError(e.message)}
    finally{setPhase('idle')}
  }
  function release(){
    const r=recording.current
    if(!r)return
    recording.current=null
    clearTimeout(r.timer);cancelAnimationFrame(r.frame)
    r.stream?.getTracks().forEach(t=>t.stop())
    r.ctx?.close()
    meter.current.style.transform='scale(1)'
  }
  function stop(){
    const r=recording.current
    if(!r)return
    release()
    const pcm=new Int16Array(r.samples.length)
    r.samples.forEach((x,i)=>pcm[i]=Math.max(-1,Math.min(1,x))*32767)
    submit(pcm,true)
  }
  async function start(){
    setError('');setResults([]);setText('');setPhase('permission')
    const r={samples:[]};recording.current=r
    try{
      r.ctx=new AudioContext({sampleRate:16000})
      await r.ctx.resume()
      r.stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}})
      await r.ctx.audioWorklet.addModule('/pcm.js')
      const input=r.ctx.createMediaStreamSource(r.stream)
      const node=new AudioWorkletNode(r.ctx,'recorder')
      node.port.onmessage=({data})=>{
        if(recording.current===r && r.samples.length<240000)r.samples.push(...data)
      }
      input.connect(node).connect(r.ctx.destination)
      const analyser=r.ctx.createAnalyser()
      input.connect(analyser)
      const data=new Uint8Array(analyser.frequencyBinCount)
      function animate(){
        analyser.getByteFrequencyData(data)
        meter.current.style.transform='scale('+(1+Math.max(...data)/970)+')'
        r.frame=requestAnimationFrame(animate)
      }
      animate();setPhase('listening');r.timer=setTimeout(stop,15000)
    }catch(e){
      release();setPhase('idle')
      setError(e.name==='NotAllowedError'?'Allow microphone access in your browser or type below.':'Microphone unavailable. Try Chrome or Edge, or type below.')
    }
  }
  const pretty=k=>k.split('/')[1].replaceAll('_',' ').replace(/([a-z])([A-Z])/g,'$1 $2')
  return <main>
    <header><b>◈ &nbsp; Intent Lab</b><small>● &nbsp; {import.meta.env.VITE_HOSTED ? 'Cloud inference' : 'Local inference'}</small></header>
    <div className="intro"><label>VOICE CLASSIFIER &nbsp; / &nbsp; 01</label><h1>Speak your request.</h1>
      <p>Explore how a few-shot model recognizes 21 English intents.</p></div>
    <section>
      <article className="capture">
        <div className="orb"><div ref={meter} className="halo"/>
        <button className={'mic '+(listening?'active':'')} aria-label={listening?'Stop recording':'Start recording'} disabled={busy&&!listening} onClick={listening?stop:start}>
          {listening?'■':<svg width="38" viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="2"><rect x="11" y="3" width="10" height="17" rx="5"/><path d="M6 14v1a10 10 0 0 0 20 0v-1M16 25v5M11 30h10"/></svg>}
        </button></div>
        <strong aria-live="polite">{{idle:'Tap the mic to speak',permission:'Waiting for microphone…',listening:'Listening · Tap to finish',thinking:'Analyzing… First request may take a minute.'}[phase]}</strong>
        <p>{import.meta.env.VITE_HOSTED ? 'Up to 15 seconds · Audio and text go to Render for prediction. Avoid sensitive details.' : 'Up to 15 seconds · Audio stays on device'}</p>
        <form onSubmit={e=>{e.preventDefault();submit(text)}}>
          <label htmlFor="request">TRANSCRIPT</label>
          <textarea id="request" value={text} disabled={busy} onChange={e=>{setText(e.target.value);setResults([]);setError('')}} placeholder="Or type a short request here…" maxLength={300}/>
          <button disabled={busy||!text.trim()}>Detect intent &nbsp; →</button>
        </form>
        {error&&<p role="alert">{error}</p>}
      </article>
      <article className="output" aria-live="polite"><label>MODEL OUTPUT</label>
        {results.length?<><h2>{pretty(results[0].label)}</h2><p>{results[0].label.split('/')[0]} · Top match</p>
          {results.map(({label,score})=><div className="row" key={label}><div>{pretty(label)}<b>{score}%</b></div><aside><i style={{width:score+'%'}}/></aside></div>)}
          <p>Relative scores across supported intents. Unrelated requests can still receive a match.</p></>:<>
          <h2>Try a phrase</h2><p>Speak one of these or select it to test the text directly.</p>
          {['How can I change my PIN?','Play some jazz','Set a timer for ten minutes'].map(x=><button disabled={busy} className="sample" key={x} onClick={()=>{setText(x);submit(x)}}>{x} <b>↗</b></button>)}</>}
      </article>
    </section><footer>Vosk &nbsp; / &nbsp; SimCSE + MAML &nbsp; / &nbsp; Checkpoint 170</footer>
  </main>
}
createRoot(document.getElementById('root')).render(<App/>)
