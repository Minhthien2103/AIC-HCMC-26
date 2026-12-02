const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ctx = {};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync('baseline/retrievalBaseline/frontend/src/scripts/frame_metadata.js', 'utf8'), ctx);
const frame = {videoId: 'L14_V006', keyframeName: '001', timeSeconds: 1.25};
for (const task of ['kis', 'kis-v']) {
  for (const enabled of [false, true]) {
    const answer = ctx.buildKisQaBody(frame, task, undefined, enabled).answerSets[0].answers[0];
    assert.equal(answer.mediaItemName, enabled ? 'L14_V006.mp4' : 'L14_V006');
    assert.equal(answer.start, 1250);
    assert.equal(answer.end, 1250);
  }
}
assert.equal(ctx.buildKisQaBody(frame, 'kis-qa', '007', true).answerSets[0].answers[0].text, '007-L14_V006.mp4-1250');
assert.equal(ctx.dresMediaName('L14_V006.mp4', true), 'L14_V006.mp4');
assert.equal(ctx.dresMediaName('L14_V006.MP4', true), 'L14_V006.mp4');
assert.equal(frame.videoId, 'L14_V006');
console.log('PASS MP4 toggle, no duplicate suffix, timestamp/QA/metadata preserved; no network');
