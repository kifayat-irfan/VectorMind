"use strict";
const STOP=new Set("a an the is are was were be been being to of in on for and or with how do does did can i you it this that what when where which who why from by at as into about use using used".split(" "));
const tokenize=t=>(t.toLowerCase().match(/[a-z0-9][a-z0-9_.-]*/g)||[]).map(w=>w.replace(/[.-]+$/,"")).filter(w=>w.length>1&&!STOP.has(w));
function buildIndex(items){
  const docs=items.map(c=>tokenize(c.text)); const df=new Map(); let total=0;
  docs.forEach(d=>{total+=d.length; new Set(d).forEach(w=>df.set(w,(df.get(w)||0)+1));});
  const avg=total/Math.max(1,docs.length), N=docs.length;
  const idf=w=>Math.log(1+(N-(df.get(w)||0)+0.5)/((df.get(w)||0)+0.5));
  const tf=docs.map(d=>{const m=new Map(); d.forEach(w=>m.set(w,(m.get(w)||0)+1)); return m;});
  const norms=tf.map(m=>{let s=0; m.forEach((c,w)=>{const v=(1+Math.log(c))*idf(w); s+=v*v;}); return Math.sqrt(s)||1;});
  return {items,docs,df,avg,idf,tf,norms,N};
}
function search(idx,query,topK=6){
  const q=[...new Set(tokenize(query))]; if(!q.length) return {hits:[],coverage:0,q};
  const bm=new Float64Array(idx.N), cos=new Float64Array(idx.N);
  let qnorm=0; const qw=q.map(w=>{const v=idx.idf(w); qnorm+=v*v; return v;}); qnorm=Math.sqrt(qnorm)||1;
  q.forEach((w,qi)=>{ if(!idx.df.has(w)) return; const idfv=idx.idf(w);
    for(let i=0;i<idx.N;i++){ const f=idx.tf[i].get(w); if(!f) continue;
      const dl=idx.docs[i].length;
      bm[i]+=idfv*(f*2.5)/(f+1.5*(0.25+0.75*dl/idx.avg));
      cos[i]+=((1+Math.log(f))*idfv)*(qw[qi])/(idx.norms[i]*qnorm);
    }});
  const rank=arr=>[...arr.keys()].filter(i=>arr[i]>0).sort((a,b)=>arr[b]-arr[a]).slice(0,30);
  const rrf=new Map();
  [rank(bm),rank(cos)].forEach(list=>list.forEach((i,r)=>rrf.set(i,(rrf.get(i)||0)+1/(60+r+1))));
  const order=[...rrf.keys()].sort((a,b)=>rrf.get(b)-rrf.get(a)).slice(0,topK);
  const union=new Set(); order.slice(0,3).forEach(i=>q.forEach(w=>{if(idx.tf[i].has(w))union.add(w);}));
  const hits=order.map(i=>({...idx.items[i],bm25:+bm[i].toFixed(2),cosine:+cos[i].toFixed(3),rrf:+rrf.get(i).toFixed(4)}));
  return {hits,coverage:q.length?union.size/q.length:0,q,topBm25:hits.length?hits[0].bm25:0};
}
function sentences(text){
  const t=text.replace(/^[A-Za-z.]+ — Source: \S+/,"").replace(/##[^\n¶]*¶/g," ").replace(/¶/g," ");
  return t.replace(/\s+/g," ").split(/(?<=[.!?])\s+(?=[A-Z0-9`])/).map(s=>s.trim().replace(/^#+\s*/,""))
    .filter(s=>s.length>=50&&s.length<=330&&!/[¶•#]|https?:|\$ref|deprecated/.test(s)
      &&(s.match(/[^a-zA-Z0-9 ,.'()\-:;/%]/g)||[]).length<12
      &&(s.match(/[a-z]{3,}/g)||[]).length>=7);
}
function extractiveAnswer(query,hits){
  const q=new Set(tokenize(query)); const picked=[]; const seen=new Set();
  hits.slice(0,4).forEach((h,hi)=>{
    const scored=sentences(h.text).map(s=>{const t=new Set(tokenize(s)); let ov=0; q.forEach(w=>{if(t.has(w))ov++;});
      return {s,score:ov*2+(hi===0?0.6:0)-Math.abs(s.length-170)/600};}).sort((a,b)=>b.score-a.score);
    let taken=0;
    for(const c of scored){ if(taken>=(hi===0?2:1)||picked.length>=5) break;
      const key=c.s.slice(0,70).toLowerCase(); if(seen.has(key)||c.score<1.4) continue;
      seen.add(key); picked.push({text:c.s,marker:hi+1}); taken++; }
  });
  return picked;
}
if(typeof module!=="undefined") module.exports={tokenize,buildIndex,search,extractiveAnswer};

/* ---------- UI ---------- */
if(typeof document!=="undefined"){
const WS={
 fastapi:{name:"FastAPI",label:"FastAPI documentation",color:"#0ea47a",samples:["How do I declare a path parameter with a type?","How does dependency injection work with Depends?","How do I handle CORS in FastAPI?","How do I return a custom status code?"]},
 vuejs:{name:"Vue.js",label:"Vue.js documentation",color:"#42b883",samples:["How does reactivity work with ref?","How do I define props in a component?","What is the Composition API?","How do I use v-model on a component?"]},
 vite:{name:"Vite",label:"Vite documentation",color:"#a855f7",samples:["How do I configure a dev server proxy?","How does Vite handle environment variables?","How do I build for production?","What plugins does Vite support?"]}
};
let current="fastapi", index=null, corpus=null, busy=false;
const $=s=>document.querySelector(s);
const esc=s=>s.replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const prettySrc=s=>s.replace(/\.pdf$/,"").replace(/__/g," / ").replace(/-/g," ");
async function loadWorkspace(id){
  current=id; index=null; corpus=null;
  document.querySelectorAll(".ws-btn").forEach(b=>b.classList.toggle("active",b.dataset.ws===id));
  $("#wsTitle").textContent=WS[id].name+" workspace";
  $("#wsSub").textContent="Demo corpus: "+WS[id].label+" · isolated index";
  $("#samples").innerHTML=WS[id].samples.map(s=>`<button class="chip">${esc(s)}</button>`).join("");
  document.querySelectorAll(".chip").forEach(c=>c.onclick=()=>ask(c.textContent));
  $("#chat").innerHTML=`<div class="empty"><div class="empty-mark">◈</div><h2>Ask the ${WS[id].name} docs</h2><p>Retrieval runs entirely in your browser over this workspace's isolated index. Every answer is extractive — built only from retrieved passages, with page citations.</p></div>`;
  $("#sources").innerHTML=`<div class="src-empty">Sources for your answer will appear here with exact PDF page numbers.</div>`;
  $("#status").textContent="Loading index…"; $("#status").className="status loading";
  try{
    const r=await fetch(`data/${id}.json.gz`); if(!r.ok) throw new Error("HTTP "+r.status);
    const stream=r.body.pipeThrough(new DecompressionStream("gzip"));
    corpus=await new Response(stream).json(); index=buildIndex(corpus.items);
    $("#statChunks").textContent=corpus.chunks.toLocaleString();
    $("#statPdfs").textContent=corpus.pdfs;
    $("#status").textContent="Index ready · "+corpus.chunks.toLocaleString()+" chunks"; $("#status").className="status ok";
  }catch(e){ $("#status").textContent="Index failed to load — check connection and reload."; $("#status").className="status err"; }
}
function addMsg(html,cls){ const d=document.createElement("div"); d.className="msg "+cls; d.innerHTML=html;
  const empty=$("#chat .empty"); if(empty) empty.remove(); $("#chat").appendChild(d);
  $("#chat").scrollTop=$("#chat").scrollHeight; return d; }
async function ask(q){
  q=(q||"").trim(); if(!q||busy) return;
  if(!index){ addMsg("The workspace index is still loading — try again in a moment.","bot error"); return; }
  busy=true; $("#input").value=""; addMsg(esc(q),"user");
  const thinking=addMsg(`<span class="dots"><i></i><i></i><i></i></span> Searching ${WS[current].name} index (BM25 + TF-IDF)…`,"bot thinking");
  await new Promise(r=>setTimeout(r,350));
  const t0=performance.now(); const {hits,coverage,topBm25}=search(index,q,6);
  const ms=Math.max(1,Math.round(performance.now()-t0));
  thinking.remove();
  const noAnswer=!hits.length||coverage<0.34||topBm25<2.0;
  if(noAnswer){
    addMsg(`<div class="ans-head"><span class="badge warn">No grounded answer</span><span class="meta">${ms} ms · ${WS[current].name} workspace</span></div>
      <p>I couldn't find sufficiently relevant passages in the <b>${WS[current].label}</b> demo corpus to answer that honestly, so I won't guess. Try rephrasing with terms from the docs, or switch workspace if the topic belongs elsewhere.</p>`,"bot");
    $("#sources").innerHTML=`<div class="src-empty">No sources met the relevance threshold for this question (term coverage ${Math.round(coverage*100)}%).</div>`;
  }else{
    const parts=extractiveAnswer(q,hits);
    const body=parts.length?parts.map(p=>`${esc(p.text)} <sup class="cite">[${p.marker}]</sup>`).join(" ")
      : esc(hits[0].text.replace(/\s+/g," ").slice(0,420))+"… <sup class='cite'>[1]</sup>";
    addMsg(`<div class="ans-head"><span class="badge">Extractive answer</span><span class="meta">${ms} ms · coverage ${Math.round(coverage*100)}% · ${WS[current].name} only</span></div><p>${body}</p>
      <p class="ans-note">Composed verbatim from the retrieved passages at right — no LLM generation in this static demo, so nothing here is invented.</p>`,"bot");
    $("#sources").innerHTML=hits.map((h,i)=>`<article class="src"><div class="src-top"><span class="src-num">[${i+1}]</span><b>${esc(prettySrc(h.source))}</b></div>
      <div class="src-meta">${esc(h.source)} · page ${h.page} · chunk ${h.chunk}</div>
      <p>${esc(h.text.replace(/\s+/g," ").slice(0,300))}…</p>
      <div class="src-scores">BM25 ${h.bm25} · TF-IDF cos ${h.cosine} · RRF ${h.rrf}</div></article>`).join("");
  }
  busy=false; $("#chat").scrollTop=$("#chat").scrollHeight;
}
document.querySelectorAll(".ws-btn").forEach(b=>b.onclick=()=>{if(b.dataset.ws!==current)loadWorkspace(b.dataset.ws);});
$("#send").onclick=()=>ask($("#input").value);
$("#input").addEventListener("keydown",e=>{if(e.key==="Enter")ask(e.target.value);});
$("#srcToggle").onclick=()=>document.body.classList.toggle("show-sources");
const params=new URLSearchParams(location.search);
loadWorkspace(WS[params.get("ws")]?params.get("ws"):"fastapi").then(()=>{const q=params.get("q"); if(q) ask(q);});
}
