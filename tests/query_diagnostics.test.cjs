const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

function fixture(fetch) {
  const elements = new Map();
  const get = id => { if (!elements.has(id)) elements.set(id, {addEventListener() {}, value:''}); return elements.get(id); };
  const updates = [];
  const context = vm.createContext({document:{getElementById:get, querySelectorAll:()=>[]},
    window:{}, console:{log() {}, error() {}}, AbortController, performance, debounce:fn=>fn,
    searchCache:new Map(), currentAbortController:null, fetch,
    toggleLoadingIndicator() {}, updateUIWithSearchResults:items=>updates.push(items)});
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../baseline/retrievalBaseline/frontend/src/scripts/query_backend.js'), 'utf8'), context);
  return {get, updates, run:code=>vm.runInContext(code, context)};
}
const payload = {kq:[{id:1}],query_preparation:[{source:'local_llm', english:['Cyclist number 71', 'A cyclist'], chunks:['Cyclist number 71'], token_counts:[5],token_limit:64,warnings:[]}]};

test('ASR text is sent literally and missing transcripts are not hidden by cached results', async () => {
  const requests=[];
  const f=fixture(async(url, options)=>{
    requests.push(JSON.parse(options.body));
    return {ok:true,json:async()=>({...payload, asr_warning:'Chưa có transcript ASR'})};
  });
  await f.run("performSearchMulti(['festival'], '115', 'múa lân, lễ hội')");
  await f.run("performSearchMulti(['festival'], '115', 'múa lân, lễ hội')");
  assert.equal(requests.length, 2);
  assert.equal(requests[0].asr_text, 'múa lân, lễ hội');
  assert.equal(requests[0].ocr_text, '115');
  assert.match(f.get('query-error').textContent, /Chưa có transcript ASR/);
});

test('actual English query remains visible on a cache hit', async () => {
  let calls=0;
  const f=fixture(async()=>{calls++; return {ok:true,json:async()=>payload};});
  await f.run("performSearchMulti(['đua xe đạp'])");
  assert.match(f.get('query-diagnostics-text').textContent, /Cyclist number 71/);
  assert.equal(f.get('query-translation').hidden, false);
  assert.match(f.get('query-translation').textContent, /Cyclist number 71/);
  assert.doesNotMatch(f.get('query-translation').textContent, /A cyclist/);
  f.get('query-diagnostics-text').textContent='stale';
  await f.run("performSearchMulti(['đua xe đạp'])");
  assert.equal(calls,1);
  assert.match(f.get('query-diagnostics-text').textContent, /Cyclist number 71/);
  assert.match(f.get('query-translation').textContent, /Cyclist number 71/);
});

test('primary translation supports events and clears on a new request without diagnostics', () => {
  const f=fixture();
  f.run(`showQueryPreparation({query_preparation:[
    {english:['A white lion-dance costume', 'other']},
    {english:['<img src=x onerror=alert(1)>']}
  ]})`);
  assert.match(f.get('query-translation').textContent, /Sự kiện 1: A white lion-dance costume/);
  assert.match(f.get('query-translation').textContent, /Sự kiện 2: <img/);
  assert.equal(f.get('query-translation').innerHTML, undefined);
  f.run('showQueryPreparation(null)');
  assert.equal(f.get('query-translation').hidden, true);
  assert.equal(f.get('query-translation').textContent, '');
});

test('search failure identifies the API for diagnosis', async () => {
  const f=fixture(async()=>({ok:false,json:async()=>({detail:'Search backend unavailable'})}));
  await f.run("performSearchMulti(['test'])");
  assert.match(f.get('query-error').textContent, /Search backend unavailable/);
  assert.match(f.get('query-error').textContent, /http:\/\/localhost:8006\/TextQuery/);
  assert.equal(f.get('query-translation').hidden, true);
});

test('search error is shown and previous frames are cleared; failed queries are not cached', async () => {
  let calls=0;
  const f=fixture(async()=>{calls++; return {ok:false,json:async()=>({detail:'Search backend unavailable'})};});
  await f.run("performSearchMulti(['đua xe đạp'])");
  assert.equal(f.get('query-error').hidden,false);
  assert.match(f.get('query-error').textContent,/Search backend unavailable/);
  assert.equal(f.updates.at(-1).length,0);
  await f.run("performSearchMulti(['đua xe đạp'])");
  assert.equal(calls,2);
});

test('image search failure is shown instead of leaving old frames on screen', async () => {
  const f=fixture(async()=>({ok:false,status:500,json:async()=>({detail:'FAISS index not loaded'})}));
  const area={style:{display:'block'}, querySelector:()=>({src:'data:image/png;base64,AAAA'})};
  f.get('search-scene-1').querySelector=selector=>selector==='.image-drop-area' ? area : null;
  await f.run('performSearchFromInputs()');
  assert.equal(f.get('query-error').hidden,false);
  assert.match(f.get('query-error').textContent,/FAISS index not loaded/);
  assert.equal(f.updates.at(-1).length,0);
});

test('ASR alone searches without a description; empty inputs send nothing', async () => {
  const requests=[];
  const f=fixture(async(url, options)=>{
    requests.push({url, body:JSON.parse(options.body)});
    return {ok:true,json:async()=>({kq:[{id:7}], queries:[]})};
  });
  f.get('search-scene-1').querySelector=()=>null;
  await f.run('performSearchFromInputs()');
  assert.equal(requests.length, 0);
  f.get('asr-text-input').value=' múa lân ';
  await f.run('performSearchFromInputs()');
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /\/TextQuery$/);
  assert.equal(requests[0].body.asr_text, 'múa lân');
  assert.equal(f.updates.at(-1)[0].id, 7);
});

test('OCR alone searches without a description and shows the OCR warning', async () => {
  const requests=[];
  const f=fixture(async(url, options)=>{
    requests.push(JSON.parse(options.body));
    return {ok:true,json:async()=>({kq:[], queries:[], ocr_warning:'Không có chữ trên hình khớp OCR.'})};
  });
  f.get('search-scene-1').querySelector=()=>null;
  f.get('ocr-text-input').value=' 115 ';
  await f.run('performSearchFromInputs()');
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(requests.length, 1);
  assert.equal(requests[0].ocr_text, '115');
  assert.match(f.get('query-error').textContent, /khớp OCR/);
});

test('late response cannot replace a newer cached result and its query explanation', async () => {
  let finish;
  const f=fixture(async(url,options)=>{
    const q=JSON.parse(options.body).queries[0];
    if(q==='slow') return new Promise(resolve=>{finish=resolve;});
    return {ok:true,json:async()=>payload};
  });
  await f.run("performSearchMulti(['cached'])");
  const slow=f.run("performSearchMulti(['slow'])");
  await f.run("performSearchMulti(['cached'])");
  finish({ok:true,json:async()=>({kq:[{id:99}]})});
  await slow;
  assert.equal(f.updates.at(-1)[0].id,1);
  assert.match(f.get('query-diagnostics-text').textContent,/Cyclist number 71/);
});

test('SLM support hints and quiet ASR miss display in diagnostics without triggering query-error', () => {
  const f = fixture();
  f.run(`showQueryPreparation({
    query_preparation: [{source: 'local_llm', english: ['A booth with banner'], chunks: ['A booth with banner'], token_counts: [4], token_limit: 64, warnings: []}],
    ocr_mode: 'slm',
    slm_ocr: ['HTV7'],
    asr_mode: 'slm',
    slm_asr: ['múa lân'],
    asr_notice: 'Không có frame ứng viên khớp ASR; giữ nguyên thứ hạng.',
  })`);
  assert.equal(f.get('query-error').hidden, true);
  assert.equal(f.get('query-diagnostics').hidden, false);
  const diag = f.get('query-diagnostics-text').textContent;
  assert.match(diag, /OCR \(SLM\): HTV7/);
  assert.match(diag, /ASR \(SLM\): múa lân/);
  assert.match(diag, /ASR: Không có frame ứng viên khớp ASR; giữ nguyên thứ hạng\./);
});
