// Runs the REAL function bodies from the flow JSON with a mocked Node-RED runtime.
// Usage: node test_watchdog.js <path-to-flow.json>
const fs = require('fs');
const flow = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const byName = n => flow.find(x => x.name === n);
const wdNode = flow.find(x => x.id === 'wd_hb');
const gateNode = flow.find(x => x.id === 'sim_gate_hb');
const setNode = flow.find(x => x.id === 'sim_set_hb');
const wiring = flow.filter(x => x.z === 'tab_hb' || x.id?.startsWith('ui_'));
const failures = [];
const check = (cond, msg) => { if (!cond) failures.push(msg); console.log((cond ? 'PASS ' : 'FAIL ') + msg); };

function make(body) {
  return new Function('msg', 'context', 'node', 'flow', 'setTimeout', 'clearTimeout', body);
}
const ctxStore = {}; const context = { get: k => ctxStore[k], set: (k, v) => { ctxStore[k] = v; } };
const flowStore = {}; const flowMock = { get: k => flowStore[k], set: (k, v) => { flowStore[k] = v; } };
const sent = [];  // async sends from the timer: [output1msgs, output2msgs] arrays
const node = { send: arr => sent.push(arr), warn() {}, error() {} };

const wdFn = make(wdNode.func);
const gateFn = make(gateNode.func);
const setFn = make(setNode.func);
const run = (fn, m) => fn(m, context, node, flowMock, setTimeout, clearTimeout);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const isStatus = (arr, text) => arr && arr[0] && arr[0].payload === text;

(async () => {
  // Wiring sanity: watchdog has 2 outputs and both feed the right nodes.
  check(wdNode.outputs === 2, 'watchdog has 2 outputs');
  check(wdNode.wires[0].includes('ui_status_hb') && wdNode.wires[1].includes('ui_toast_hb'), 'output 1 -> status text, output 2 -> offline toast');

  // 1. Arm at deploy with no device: must go offline after 3 s, exactly one alert.
  run(wdFn, { topic: 'start', payload: '' });
  await sleep(3400);
  check(sent.length === 1 && isStatus(sent[0], 'device offline'), 'deploy with no device -> offline after 3 s');
  check(sent[0][1] && sent[0][1].payload.startsWith('ALERT'), 'offline also emits the ALERT on output 2');

  // 2. First beat brings it online (status message, no alert).
  const r1 = run(wdFn, { topic: 'droid/heartbeat', payload: 'beat' });
  check(Array.isArray(r1) && r1[0].payload === 'device online' && r1[1] === null, 'first beat -> device online, no alert');

  // 3. Simulator on: beats every 1 s keep it online for 4 s (no false alarm).
  run(setFn, { payload: true });
  check(flowMock.get('sim_on') === true, 'simulator switch on stores flag');
  const before = sent.length;
  for (let i = 0; i < 4; i++) {
    await sleep(1000);
    const m = run(gateFn, { topic: 'droid/heartbeat', payload: 'beat' });
    if (m) run(wdFn, m);
  }
  check(sent.length === before, 'steady beats for 4 s -> no offline alert');

  // 4. Stop the simulator: after 3 s without beats -> exactly one offline alert.
  run(setFn, { payload: false });
  check(flowMock.get('sim_on') === false, 'simulator switch off stores flag');
  const beforeStop = sent.length;
  await sleep(3500);
  const newOnes = sent.slice(beforeStop);
  check(newOnes.length === 1 && isStatus(newOnes[0], 'device offline'), 'beats stop -> device offline after 3 s');
  check(newOnes.length === 1 && newOnes[0][1].payload.startsWith('ALERT'), 'beats stop -> exactly one ALERT');

  // 5. Stays quiet while still offline (no repeat alerts), then recovers.
  await sleep(2000);
  check(sent.length === beforeStop + 1, 'still offline 2 s later -> no repeat alert');
  const rec = run(wdFn, { topic: 'droid/heartbeat', payload: 'beat' });
  check(rec[0].payload === 'device online' && rec[1] === null, 'beat after offline -> device online, no alert');

  // 6. Gate drops beats when the simulator is off.
  check(run(gateFn, { topic: 'droid/heartbeat' }) === null || flowMock.get('sim_on') === true, 'gate drops simulated beats while switch is off');

  console.log(failures.length ? `\n${failures.length} FAILED` : '\nALL CHECKS PASSED');
  process.exit(failures.length ? 1 : 0);
})();
