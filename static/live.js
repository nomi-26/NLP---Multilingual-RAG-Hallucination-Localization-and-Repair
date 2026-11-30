/* Live traditional RAG adapter. Existing theme, navigation and sample demo stay intact. */
const demoRenderTurn = renderTurn;
const demoRenderEvidence = renderEvidence;
const demoReadDocument = readDocument;
const demoRemoveDocument = removeDocument;
let liveLoading = false;
let customReady = false;
const chatSession=crypto.randomUUID();
window.addEventListener('pagehide',()=>navigator.sendBeacon('/api/chat-session/'+chatSession+'/end')); 

async function api(path, options = {}) {
  const response = await fetch(path, {...options,headers:{...options.headers,'X-Chat-Session':chatSession}});
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Request failed (' + response.status + ').');
  return body;
}
const post = (path, body) => api(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});

function documentFromApi(doc) {
  return {...doc, live:true, state:doc.status, error:doc.error,
    detail:doc.status === 'ready' ? 'Indexed · ' + doc.page_count + ' page(s) · ' + doc.language : 'Extracting / embedding on CPU…'};
}

renderFiles = function() {
  const selected = $('scope').value;
  $('file-list').innerHTML = state.docs.map(doc => {
    const detail = doc.error || doc.detail || (doc.id === 'sample' ? 'Sample demo only' : doc.state);
    return '<li class="file-row"><strong>' + escapeHtml(doc.name) + '</strong><span data-state="' + doc.state + '">' +
      escapeHtml(detail) + '</span>' + (doc.state==='processing' ? '<div role="status" aria-live="polite"><progress aria-label="Document indexing" style="width:100%;accent-color:#7c6cf2" '+(doc.total_chunks ? 'max="'+doc.total_chunks+'" value="'+doc.completed_chunks+'"' : '')+'></progress><small>'+ (doc.total_chunks ? Math.floor(100*doc.completed_chunks/doc.total_chunks)+'% - '+doc.completed_chunks+' / '+doc.total_chunks+' chunks embedded' : 'Preparing document and counting chunks...')+'</small></div>' : '') + (doc.warnings?.length ? '<p class="notice">' + escapeHtml(doc.warnings.join(' ')) + '</p>' : '') +
      '<div class="file-actions">' + (doc.state === 'ready' ? '<button class="text-btn" data-source="' + doc.id + '">Read document</button>' : '') +
      '<button class="text-btn" data-remove="' + doc.id + '">Remove</button></div></li>';
  }).join('');
  $('scope').replaceChildren(new Option('All uploaded documents', ''));
  for (const doc of state.docs.filter(d => d.state === 'ready')) $('scope').add(new Option(doc.name, doc.id));
  $('scope').value = [...$('scope').options].some(o => o.value === selected) ? selected : '';
};

async function refreshDocuments() {
  if (liveLoading) return;
  liveLoading = true;
  try {
    const docs = await api('/api/documents');
    const samples = state.docs.filter(d => d.id === 'sample');
    state.docs = [...samples, ...docs.map(documentFromApi)];
    renderFiles();
    const ready=state.docs.some(d=>d.state==='ready' && (!$('scope').value || d.id===$('scope').value));
    $('send').disabled=state.busy || !ready || !customReady;
    if(!ready && docs.some(d=>d.status==='processing')) $('document-status').textContent='Your document is still indexing on CPU. Wait for Indexed before asking; long PDFs can take several minutes. No need to upload again.';
    if(ready) $('document-status').textContent='Document indexing complete.';
    else if(!docs.some(d=>d.status==='processing')) $('document-status').textContent='';
    const availability=await api('/api/custom/status');
    customReady=availability.ready || availability.verifier_review?.ready;
    $('send').disabled=state.busy || !ready || !customReady;
    $('engine-status').textContent=availability.ready ? (availability.experimental ? 'Custom models: trained, evaluation pending' : 'Custom models: evaluated') : availability.verifier_review?.ready ? 'Experimental verifier + local recheck' : 'Custom models unavailable';
    $('engine-status').title=availability.experimental ? 'Full training completed. Independent held-out evaluation is pending.' : '';
    const health = await api('/api/health');
    $('live-status').textContent = 'CPU embeddings: ' + health.embedding_status + ' · Chroma chunks: ' + health.chroma_chunks +
      ' · Generator: ' + health.generation_model + ' (' + health.generation_provider + ')';
  } catch (error) {
    $('live-status').textContent = error.message;
  } finally { liveLoading = false; }
}

addFiles = async function(files) {
  for (const file of files) {
    $('document-status').textContent = 'Uploading ' + file.name + '…';
    try {
      const form = new FormData(); form.append('file', file);
      await api('/api/documents', {method:'POST', body:form});
      $('document-status').textContent = file.name + ' uploaded. CPU indexing may take a little time.';
    } catch (error) { $('document-status').textContent = error.message; }
  }
  await refreshDocuments();
};

removeDocument = async function(id) {
  if (id === 'sample') return demoRemoveDocument(id);
  try {
    await api('/api/documents/' + encodeURIComponent(id), {method:'DELETE'});
    state.docs = state.docs.filter(d => d.id !== id);
    renderFiles();
    $('document-status').textContent = 'Removed from future retrieval. Saved runs retain their original source snapshots.';
  } catch (error) { $('document-status').textContent = error.message; }
};

function citationButtons(text, run) {
  return text.split(/(\[\d+\])/g).map(part => {
    const match = /^\[(\d+)\]$/.exec(part);
    const n = match ? Number(match[1]) : 0;
    return n >= 1 && n <= run.passages.length
      ? '<button type="button" class="cite" data-live-citation="' + n + '">' + part + '</button>'
      : escapeHtml(part);
  }).join('');
}

function renderedDraft(run, view='original') {
  if(view==='fixed' && run.review?.status==='completed') return citationButtons(run.review.reviewed_answer,run);
  if(view==='fixed' && run.custom?.safe_answer) return '<span class="span supported" title="Evidence-grounded abstention">'+citationButtons(run.custom.safe_answer.text,run)+'</span>';
  if(view==='fixed' && run.custom?.status==='completed'){
    const chars=Array.from(run.draft);let cursor=0,html='';
    for(const claim of [...run.custom.claims].sort((a,b)=>a.start-b.start)){
      if(claim.repair?.status!=='accepted' || !claim.repair.text || claim.start<cursor || chars.slice(claim.start,claim.end).join('')!==claim.text) continue;
      html+=citationButtons(chars.slice(cursor,claim.start).join(''),run)+'<span class="span supported">'+citationButtons(claim.repair.text,run)+'</span>';
      cursor=claim.end;
    }
    return html+citationButtons(chars.slice(cursor).join(''),run);
  }
  if (run.custom?.status !== 'completed') return citationButtons(run.draft,run);
  if(run.custom.answerability?.verdict==='supported' && run.custom.claims.every(c=>c.verdict==='supported'))
    return '<span class="span supported">'+citationButtons(run.draft,run)+'</span>';
  if(run.custom.answerability?.verdict==='insufficient' && !run.custom.safe_answer && run.custom.claims.every(c=>!c.requires_repair))
    return '<span class="span insufficient">'+citationButtons(run.draft,run)+'</span>';
  let spans=run.custom.claims.flatMap((claim,index)=>(claim.spans||[]).map(s=>({...s,index,verdict:run.custom.answerability?.verdict==='not_established' && claim.requires_repair?'flagged':claim.verdict}))).sort((a,b)=>a.start-b.start);
  if(run.custom.answerability?.verdict==='not_established' || run.custom.answerability?.verdict==='contradicted'){
    run.custom.claims.forEach((claim,index)=>{
      if(claim.requires_repair && !(claim.spans||[]).length)
        spans.push({start:claim.start,end:claim.end,text:claim.text,index,verdict:'flagged'});
    });
    spans.sort((a,b)=>a.start-b.start);
  }
  const choice=run.custom.safe_answer?.unsupported_choice;
  if(choice){
    const index=run.custom.claims.findIndex(c=>c.start<=choice.start && c.end>=choice.end);
    spans=spans.filter(s=>s.end<=choice.start || s.start>=choice.end);
    spans.push({...choice,index,verdict:'flagged'});
    spans.sort((a,b)=>a.start-b.start);
  }
  const characters=Array.from(run.draft);
  let offset=0, html='';
  for (const span of spans) {
    if (span.start<offset || characters.slice(span.start,span.end).join('')!==span.text) continue;
    html+=citationButtons(characters.slice(offset,span.start).join(''),run)+'<button class="span '+escapeHtml(span.verdict)+'" data-custom-claim="'+span.index+'">'+escapeHtml(span.text)+'</button>';
    offset=span.end;
  }
  return html+citationButtons(characters.slice(offset).join(''),run);
}

const liveStages=['Retrieve source passages','Generate the original draft','Verify answer claims','Localize flagged spans if needed','Repair flagged claims if possible'];
function stageList(completed,run=null){
  const labels=[...liveStages];
  if(run?.custom?.status==='completed' && !run.custom.claims.some(c=>c.requires_repair)){
    labels[3]='Localization skipped: no flagged claims';
    labels[4]='Repair skipped: no correction needed';
  }
  return '<ol class="live-stages">'+labels.map((label,index)=>'<li data-stage-state="'+(index<completed?'done':index===completed?'active':'pending')+'"><span aria-hidden="true">'+(index<completed?'✓':index===completed?'●':'○')+'</span> '+escapeHtml(label)+'</li>').join('')+'</ol>';
}

renderTurn = function(turn) {
  if (!turn.live) return demoRenderTurn(turn);
  const run = turn.run;
  const text = turn.progress || run?.error?.message || '';
  const repaired=run?.custom?.claims?.filter(c=>c.repair?.status==='accepted').length || 0;
  const hasRevision=run?.review?.status==='completed' || !!run?.custom?.safe_answer || repaired>0;
  const fixed=turn.view==='fixed' && hasRevision;
  const tabs=run?.draft && hasRevision ? '<div class="tabs" role="group" aria-label="Answer version"><button data-live-view="original" aria-pressed="'+!fixed+'">Original Answer</button><button data-live-view="fixed" aria-pressed="'+fixed+'">'+(run.review?'After Recheck':'After Repair')+'</button></div>' : '';
  let answer=run?.draft ? renderedDraft(run,fixed?'fixed':'original') : '';
  return '<article class="turn" data-turn="' + turn.id + '"><div class="question"><small>You</small>' +
    escapeHtml(turn.question) + '</div><div class="answer"><div class="answer-top"><h2>Document answer</h2>' +
    '<span class="demo">'+(run?.custom?.status==='completed'?'Custom model results':run?.review?.status==='completed'?'Experimental verifier + local recheck':'Processing')+'</span></div>'+tabs+'<div class="answer-content">' +
    (run?.draft ? '<div style="white-space:pre-wrap" lang="' + run.answer_language + '">' + answer + '</div>' :
      '<div role="status">' + escapeHtml(text) + (turn.progress?'<progress aria-label="Answer processing" max="5" value="'+(turn.completedStages||0)+'" style="display:block;width:100%;margin-top:12px;accent-color:#7360ee"></progress><small>'+(turn.completedStages||0)+' / 5 stages completed. '+Math.floor((Date.now()-turn.started)/1000)+' seconds elapsed</small>'+stageList(turn.completedStages||0):'')+'</div>') +
    (run?.custom?.status==='completed'?'<details class="stage-summary"><summary>Five answer stages completed</summary>'+stageList(5,run)+'</details>':'')+
    (run?.draft && fixed ? '<p class="small">'+(run.review?'Rechecked with cited passages; verifier suggestions are experimental.':run.custom?.safe_answer?'The cited sources conflict, so no single value is asserted.':repaired+' correction(s) accepted.')+'</p>' : '') +
    (run?.invalid_citations?.length ? '<p class="notice">The draft contains unavailable source numbers: ' + run.invalid_citations.join(', ') + '.</p>' : '') +
    (run?.language_warning ? '<p class="notice">'+escapeHtml(run.language_warning)+'</p>' : '') +
    (run?.finish_reason === 'MAX_TOKENS' ? '<p class="notice">Answer incomplete: the model reached its configured length limit.</p>' : '') +
    (run?.review?.recheck_finish_reason === 'MAX_TOKENS' ? '<p class="notice">Recheck incomplete: the local model reached its length limit.</p>' : '') +
    (run?.review?.message ? '<p class="notice">'+escapeHtml(run.review.message)+'</p>' : '') +
    (run?.passages?.length ? '<p class="small">Retrieved sources: ' + run.passages.map(p =>
      '<button class="cite" data-live-citation="' + p.citation + '">[' + p.citation + ']</button>').join(' ') +
      '</p><button class="text-btn" data-live-evidence>Inspect retrieved passages</button>' : '') +
    (run?.custom?.status === 'not_ready' ? '<p class="notice">Custom engine not ready: '+escapeHtml(run.custom.problems.join('; '))+'. Original draft retained.</p>' : '') +
    (run ? '<p class="small">Saved · ' + escapeHtml(run.settings.model) + ' · Answer: ' +
      escapeHtml(run.answer_language) + (run.custom?.status==='completed' ? ' · Custom results available in evidence panel.' : run.review?.status==='completed' ? ' · Experimental verifier and local recheck applied; accuracy unproven.' : ' · No hallucination verification or repair applied.')+'</p>' : '') +
    '</div></div></article>';
};

renderEvidence = function() {
  const turn = currentTurn();
  if (!turn?.live) return demoRenderEvidence();

  const answerability=turn.run?.custom?.answerability;
  $('details').innerHTML = answerability ? '<div class="source evidence-card '+escapeHtml(answerability.verdict)+'"><span class="verdict '+escapeHtml(answerability.verdict)+'">'+escapeHtml(answerability.label)+'</span><p class="small">'+escapeHtml(answerability.reason)+'</p></div>' : '';
  $('details').innerHTML +=
    (turn.run?.passages || []).map(p => '<div class="source"><strong>[' + p.citation + '] ' + escapeHtml(p.name) +
      '</strong><p class="small">Page ' + p.page + ' · cosine ' + p.score.toFixed(3) + '</p><blockquote>' + escapeHtml(p.text) +
      '</blockquote><button class="text-btn" data-live-citation="' + p.citation + '" data-live-turn="' + turn.id + '">Open source page</button></div>').join('');
  if (turn.run?.custom?.status==='completed') $('details').innerHTML += '<p class="small" style="margin-top:.8rem">Claim checks</p>'+turn.run.custom.claims.map(c=>
    '<div class="source evidence-card '+escapeHtml(c.verdict)+'"><span class="verdict '+escapeHtml(c.verdict)+'">'+escapeHtml(c.verdict)+'</span><p>'+escapeHtml(c.text)+'</p>'+
    (c.repair?.status==='accepted' && c.repair.text?'<p class="small">Verified correction:</p><p>'+escapeHtml(c.repair.text)+'</p>':'')+'</div>').join('');
  if (turn.run?.custom?.safe_answer) $('details').innerHTML += '<div class="source evidence-card insufficient"><span class="verdict insufficient">Conflicting evidence</span><p>The original answer selected one value. The source lists both values without resolving the conflict.</p></div>'+
    '<div class="source evidence-card supported" data-turn="'+turn.id+'"><span class="verdict supported">Evidence-grounded response</span><p lang="'+escapeHtml(turn.run.answer_language)+'">'+citationButtons(turn.run.custom.safe_answer.text,turn.run)+'</p></div>';
  if (turn.run?.review?.verifier_claims) $('details').innerHTML += '<p class="small">Experimental verifier flags (not factual verdicts):</p>'+turn.run.review.verifier_claims.map(c=>
    '<div class="source evidence-card '+escapeHtml(c.verdict)+'"><span class="verdict '+escapeHtml(c.verdict)+'">'+escapeHtml(c.verdict)+'</span><p>'+escapeHtml(c.text)+'</p><p class="small">Confidence '+Number(c.confidence).toFixed(2)+'</p></div>').join('');
};

async function openSource(page, excerpt) {
  $('source-title').textContent = page.name;
  $('source-context').textContent = 'Page ' + page.page + ' of ' + page.page_count +
    (page.active ? '' : ' · Removed from retrieval; retained for this saved run');
  const preview = $('source-preview'); preview.hidden = false; preview.replaceChildren();
  const characters=Array.from(page.text);
  if (excerpt && characters.slice(page.start, page.end).join('') === excerpt) {
    preview.append(characters.slice(0, page.start).join(''));
    const mark = document.createElement('mark'); mark.textContent = excerpt; preview.append(mark, characters.slice(page.end).join(''));
  } else preview.textContent = page.text;
  if (page.kind === '.pdf') {
    const link = document.createElement('a');
    link.href = '/api/documents/' + page.doc_id + '/file#page=' + page.page;
    link.target = '_blank'; link.rel = 'noopener'; link.textContent = 'Open original PDF at page ' + page.page;
    preview.prepend(link, document.createElement('hr'));
  }
  if (!$('source-dialog').open) $('source-dialog').showModal();
  preview.scrollTop = 0;
  preview.querySelector('mark')?.scrollIntoView({block:'nearest'});
}

readDocument = async function(id, citation) {
  if (id === 'sample') return demoReadDocument(id, citation);
  try { await openSource(await api('/api/documents/' + id + '/pages/' + (citation?.page || 1))); }
  catch (error) { $('document-status').textContent = error.message; }
};

async function liveAsk(event) {
  event.preventDefault();
  const question = $('query').value.trim();
  if (!question || state.busy) return;
  if(!customReady){$('engine-status').textContent='Custom training and evaluation must finish before questions can run.';return;}
  if(!state.docs.some(d=>d.state==='ready' && (!$('scope').value || d.id===$('scope').value))){
    $('document-status').textContent='Please wait for your document to show Indexed before asking. Your question has been kept.';
    return;
  }
  const body = {question, scope:$('scope').value || null, answer_language:$('answer-language').value};
  state.busy = true; $('send').disabled = true; $('query').value = '';
  const turn = {id:Math.max(0, ...state.turns.map(t => t.id)) + 1, question, live:true,
    progress:'Preparing your answer',started:Date.now(),view:'original'};
  state.turns.push(turn); state.active = turn.id; renderThread(); renderEvidence();
  let checking=false;
  const ticker=setInterval(async()=>{if(!turn.progress || checking)return;checking=true;try{const status=await api('/api/chat-progress');if(turn.progress){turn.completedStages=status.completed;turn.progress=status.stage;updateTurn(turn);}}catch(error){}finally{checking=false;}},1000);
  try { turn.run = await post('/api/custom/query', body); }
  catch (error) { turn.run = {error:{message:error.message}, settings:{model:'request failed'}, answer_language:body.answer_language, passages:[]}; }
  finally {
    clearInterval(ticker);
    turn.progress = null; state.busy = false; $('send').disabled = false;
    updateTurn(turn); renderEvidence(); $('thread').scrollTop = $('thread').scrollHeight;
  }
}

// Replace only the demo submit handler; existing keyboard submission stays intact.
$('composer').removeEventListener('submit', ask);
$('composer').addEventListener('submit', liveAsk);
document.addEventListener('click', async event => {
  const control=event.target.closest('[data-live-view]');
  if(control){
    const turn=state.turns.find(t=>t.id===Number(control.closest('[data-turn]').dataset.turn));
    if(turn){turn.view=control.dataset.liveView;state.active=turn.id;updateTurn(turn);renderEvidence();}return;
  }
  const custom=event.target.closest('[data-custom-claim]');
  if (custom) {
    const turn=state.turns.find(t=>t.id===Number(custom.closest('[data-turn]')?.dataset.turn));
    if(turn){state.active=turn.id;renderEvidence();showDrawer('evidence',custom);}
    return;
  }
  const button = event.target.closest('[data-live-citation],[data-live-evidence]');
  if (!button) return;
  const id = Number(button.dataset.liveTurn || button.closest('[data-turn]')?.dataset.turn);
  const turn = state.turns.find(t => t.id === id);
  if (!turn?.run) return;
  state.active = id; renderEvidence();
  if (button.hasAttribute('data-live-evidence')) { showDrawer('evidence', button); return; }
  try {
    const page = await api('/api/runs/' + turn.run.id + '/citations/' + button.dataset.liveCitation);
    await openSource(page, page.excerpt);
  } catch (error) { $('document-status').textContent = error.message; }
});

document.addEventListener('DOMContentLoaded', async () => {
  state.turns=[];state.active=null;renderThread();renderEvidence();
  $('load-sample').hidden=true;
  const badge=document.querySelector('.app-header .demo');
  if(badge){badge.textContent='Local app';badge.title='Uploaded files use the local backend. The sample document uses simulated answers.';}
  const status=document.createElement('p');status.id='engine-status';status.className='small';status.setAttribute('role','status');$('composer').prepend(status);
  await post('/api/chat-session/'+chatSession+'/touch',{});
  setInterval(()=>post('/api/chat-session/'+chatSession+'/touch',{}).catch(()=>{}),30000);
  await refreshDocuments();
  try {
    renderThread(); renderEvidence();
  } catch (error) { $('live-status').textContent = error.message; }
  setInterval(refreshDocuments, 4000);
});
