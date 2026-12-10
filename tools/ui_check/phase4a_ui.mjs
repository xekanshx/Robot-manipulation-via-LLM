// Phase 4a browser check. Uses only Node 24, Chrome and the repository venv.
import { spawn } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, '../..');
const out = resolve(root, 'verify_out/ui_check');
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const objects = {
  cylinder: '895cf9bb20320dc3423a970fc74c4967936314edb83b1034c1cc22f985c9ea63',
  sphere: '356576ccba9538dbb83329eae628c8c4a06804a1547546f0fc5ed98ca1f362cf',
  wine_glass: 'eb081ced014fdb139115b13344f93b9651dd1d79d75958691250eff22469f50b',
  mug: '2d095264beaa4a2d5684548d96adc769f2ddb778ddfd43e80e4e4bef2ebc0995',
};
const processes = [];
let ws, nextId = 1;
const pending = new Map(), events = [];
function log(tag, data) { console.log(JSON.stringify({ tag, data })); }
async function waitFor(fn, label, timeout = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    try { const value = await fn(); if (value) return value; } catch { /* still loading */ }
    await sleep(250);
  }
  throw new Error(`Timeout waiting for ${label}`);
}
async function command(method, params = {}) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { pending.delete(id); reject(new Error(`CDP ${method} timed out`)); }, 10000);
    pending.set(id, { resolve: v => { clearTimeout(timer); resolve(v); }, reject: e => { clearTimeout(timer); reject(e); } });
    ws.send(JSON.stringify({ id, method, params }));
  });
}
async function evaluate(expression) {
  const r = await command('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.text);
  return r.result.value;
}
async function rect(selector) {
  return evaluate(`(() => { const e=document.querySelector(${JSON.stringify(selector)}); if(!e) return null; const r=e.getBoundingClientRect(); return {x:r.x+r.width/2,y:r.y+r.height/2,width:r.width,height:r.height}; })()`);
}
async function mouse(x, y, type = 'mousePressed') {
  await command('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: 1 });
}
async function click(selector) {
  const r = await rect(selector);
  if (!r) throw new Error(`Missing ${selector}`);
  await mouse(r.x, r.y); await mouse(r.x, r.y, 'mouseReleased');
}
async function key(key, code = key, modifiers = 0) {
  await command('Input.dispatchKeyEvent', { type: 'keyDown', key, code, modifiers });
  await command('Input.dispatchKeyEvent', { type: 'keyUp', key, code, modifiers });
}
async function input(selector, value) {
  await click(selector);
  await key('a', 'KeyA', 2); // Control+A
  await command('Input.insertText', { text: String(value) });
  await key('Tab', 'Tab');
}
async function screenshot(name) {
  await sleep(300);
  const r = await command('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  const path = resolve(out, name);
  await writeFile(path, Buffer.from(r.data, 'base64'));
  log('screenshot', path);
}
async function state() {
  return evaluate(`(() => ({status:document.querySelector('#status')?.textContent, overlay:document.querySelector('#overlay')?.textContent, overlayHidden:document.querySelector('#overlay')?.hidden, placeStatus:document.querySelector('#place-status')?.textContent, editorHidden:document.querySelector('#placement-editor')?.hidden, selected:document.querySelector('#saved-objects')?.value, fields:Object.fromEntries(['roll','pitch','yaw','x','y','size','mass','auto-mass'].map(k=>[k,document.querySelector('#place-'+k)?.value])), override:document.querySelector('#place-mass-override')?.checked, mode:document.querySelector('#mode-move')?.getAttribute('aria-pressed') }))()`);
}
async function selectObject(id) {
  await click('#saved-objects');
  await key('Home', 'Home');
  const n = await evaluate(`Array.from(document.querySelector('#saved-objects').options).findIndex(o=>o.value===${JSON.stringify(id)})`);
  if (n < 0) throw new Error(`Object ${id} not listed`);
  for (let i = 0; i < n; i++) await key('ArrowDown', 'ArrowDown');
  await key('Enter', 'Enter');
  await waitFor(async () => { const s = await state(); return s.selected === id && s.status === 'Loaded' && !s.editorHidden; }, 'object load', 90000);
}
async function drag(x1, y1, x2, y2) {
  await mouse(x1, y1);
  for (let i=1;i<=12;i++) await command('Input.dispatchMouseEvent', {type:'mouseMoved',x:x1+(x2-x1)*i/12,y:y1+(y2-y1)*i/12,button:'left',buttons:1});
  await mouse(x2,y2,'mouseReleased');
}
async function drop(name) {
  await click('#place-drop');
  await waitFor(async () => (await state()).placeStatus?.match(/^(settled|not_settled|fell_off_table|robot_overlap|Drop failed)/)?.[0], 'drop outcome', 60000);
  log(name, await state());
  await screenshot(name + '.png');
  await sleep(6000);
  log(name + '_end', await state());
  await screenshot(name + '_final.png');
}
async function cleanup() {
  for (const id of Object.values(objects)) {
    try { const r = await fetch(`http://127.0.0.1:8101/api/objects/${id}/placement`, { method:'DELETE' }); log('cleanup', {id,status:r.status}); }
    catch(e) { log('cleanup_error', {id,error:String(e)}); }
  }
}

await mkdir(out, { recursive: true });
try {
  const server = spawn(resolve(root,'.venv/Scripts/python.exe'), ['-m','uvicorn','llm_policy_maker.app:app','--host','127.0.0.1','--port','8101'], {cwd:root, stdio:['ignore','pipe','pipe']});
  processes.push(server);
  server.stderr.on('data', b => process.stderr.write(b));
  await waitFor(async()=>{const r=await fetch('http://127.0.0.1:8101/api/robots'); return r.ok;},'server',20000);
  const browsers = [
    ['Chrome', 'C:/Program Files/Google/Chrome/Application/chrome.exe'],
    ['Edge', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'],
  ];
  let browserReady = false;
  for (const [name, exe] of browsers) {
    const profile = resolve(out, name === 'Chrome' ? 'chrome-profile' : 'edge-profile');
    const browser = spawn(exe, ['--headless=new','--disable-gpu','--use-angle=swiftshader',
      '--enable-unsafe-swiftshader','--disable-gpu-sandbox','--no-first-run',
      '--no-default-browser-check','--remote-debugging-port=9223',
      `--user-data-dir=${profile}`,'--window-size=1600,900','about:blank'],
      {cwd:root,stdio:['ignore','pipe','pipe']});
    processes.push(browser);
    let stderr = '';
    browser.stderr.on('data', b => { stderr += b; process.stderr.write(b); });
    try {
      const page = await waitFor(async()=>{
        if (browser.exitCode !== null) throw new Error(`${name} exited ${browser.exitCode}`);
        const r=await fetch('http://127.0.0.1:9223/json/list', {signal:AbortSignal.timeout(1000)});
        return (await r.json()).find(t=>t.type==='page');
      },`${name} CDP`,20000);
      ws = new WebSocket(page.webSocketDebuggerUrl);
      await new Promise((res,rej)=>{ws.addEventListener('open',res,{once:true});ws.addEventListener('error',rej,{once:true});});
      ws.addEventListener('message', e=>{const m=JSON.parse(e.data); if(m.id){const p=pending.get(m.id);pending.delete(m.id);if(m.error)p.reject(new Error(JSON.stringify(m.error)));else p.resolve(m.result);} else if(['Runtime.consoleAPICalled','Runtime.exceptionThrown'].includes(m.method)) events.push(m);});
      await command('Page.enable'); await command('Runtime.enable');
      await command('Page.navigate',{url:'about:blank'});
      const webgl2 = await evaluate("!!document.createElement('canvas').getContext('webgl2')");
      log('webgl2', {browser:name,available:webgl2});
      if (!webgl2) throw new Error(`${name} WebGL2 context unavailable`);
      browserReady = true;
      break;
    } catch (e) {
      log('browser_failure', {browser:name,error:String(e),stderr:stderr.slice(-4000)});
      if (ws) { ws.close(); ws = null; }
      browser.kill();
    }
  }
  if (!browserReady) throw new Error('Chrome and Edge both failed CDP/WebGL2 startup');
  await command('Page.navigate',{url:'http://127.0.0.1:8101/'});
  await waitFor(async()=>await evaluate('document.readyState === "complete"'),'page',20000);
  await screenshot('01_initial.png');
  await waitFor(async()=>await evaluate('document.querySelectorAll("#scene-list button").length > 0'),'scene list',20000);
  await click('#scene-list button[data-id="upload_bench"]');
  await click('#robot-list button[data-id="franka_panda"]');
  await selectObject(objects.cylinder);
  log('selected',await state());
  await screenshot('02_cylinder_selected.png');
  // Further interaction is added after visually checking this first scene.
} catch(e) { log('fatal',{message:String(e),stack:e.stack}); }
finally {
  log('console',events.map(e=>({method:e.method,params:e.params})));
  if (ws) ws.close();
  for (const p of processes.reverse()) { p.kill(); }
}
