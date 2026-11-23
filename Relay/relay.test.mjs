import {test} from 'node:test';
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {randomBytes} from 'node:crypto';
import WebSocket from 'ws';
import {createRelay} from './server.mjs';

test('rendezvous forwards binary packets and closes the paired socket on departure', {timeout: 4000}, async () => {
  const server=createRelay();
  server.listen(0,'127.0.0.1');await once(server,'listening');
  const address=`ws://127.0.0.1:${server.address().port}/room/${randomBytes(32).toString('hex')}`;
  const a=new WebSocket(address);const readyA=once(a,'message');await once(a,'open');
  const b=new WebSocket(address);const readyB=once(b,'message');
  try {
    assert.equal(String((await readyA)[0]),'ready');assert.equal(String((await readyB)[0]),'ready');
    const bytes=randomBytes(1170);const delivered=once(b,'message');a.send(bytes);
    assert.deepEqual((await delivered)[0],bytes);
    const closed=once(b,'close');a.close();await closed;
  } finally {a.terminate();b.terminate();server.close();}
});
