import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { WebSocketServer, WebSocket } from 'ws';

export function createRelay(tls) {
  const reply = (_req, res) => { res.writeHead(404); res.end(); };
  const server = tls ? https.createServer(tls, reply) : http.createServer(reply);
  const ws = new WebSocketServer({ noServer: true, maxPayload: 1500, perMessageDeflate: false });
  const rooms = new Map();
  server.on('upgrade', (req, socket, head) => {
    const match = /^\/room\/([a-f0-9]{64})$/.exec(req.url || '');
    if (!match) return socket.destroy();
    const key = match[1];
    if ((!rooms.has(key) && rooms.size >= 256) || (rooms.get(key)?.size || 0) >= 2) return socket.destroy();
    ws.handleUpgrade(req, socket, head, peer => {
      const room = rooms.get(key) || new Set();
      room.add(peer); rooms.set(key, room);
      peer.alive = true;
      peer.on('pong', () => { peer.alive = true; });
      const expiry = setTimeout(() => { if (room.size === 1) peer.terminate(); }, 600_000);
      expiry.unref();
      peer.on('error', () => peer.terminate());
      peer.on('message', (data, binary) => {
        if (!binary || data.length === 0 || room.size !== 2) return peer.close(1008);
        for (const other of room) if (other !== peer && other.readyState === WebSocket.OPEN) {
          if (other.bufferedAmount > 262_144) continue;
          other.send(data, { binary: true });
        }
      });
      peer.on('close', () => {
        clearTimeout(expiry); room.delete(peer);
        if (rooms.get(key) === room) rooms.delete(key);
        for (const other of room) other.close(1001);
      });
      if (room.size === 2) for (const member of room) member.send('ready');
    });
  });
  const heartbeat = setInterval(() => {
    for (const peer of ws.clients) {
      if (!peer.alive) { peer.terminate(); continue; }
      peer.alive = false; peer.ping();
    }
  }, 2500);
  heartbeat.unref();
  server.on('close', () => { clearInterval(heartbeat); ws.close(); });
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const cert = process.env.RELAY_CERT, key = process.env.RELAY_KEY;
  if (Boolean(cert) !== Boolean(key)) throw new Error('RELAY_CERT and RELAY_KEY are required together');
  const tls = cert ? { cert: fs.readFileSync(cert), key: fs.readFileSync(key), minVersion: 'TLSv1.2' } : undefined;
  const host = process.env.RELAY_HOST || '127.0.0.1';
  if (!tls && !['127.0.0.1', '::1'].includes(host)) throw new Error('Public listeners require TLS');
  const port = Number(process.env.RELAY_PORT || 8787);
  createRelay(tls).listen(port, host, () => console.log(`DualScreen relay listening on ${host}:${port}`));
}
