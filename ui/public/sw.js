// OrgMemory service worker: caches only the app shell so the UI opens offline.
// API answers (POST /ask, /ask/stream, /timeline, /summarize) are never cached: they depend on the
// persona and must always come from the server.
const CACHE = 'orgmemory-shell-v2';
const APP_SHELL = ['/', '/static/app.js', '/static/styles.css', '/manifest.webmanifest',
  '/static/icon.svg', '/static/icon-192.png', '/static/icon-512.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(APP_SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  const shell = url.pathname === '/' || url.pathname === '/manifest.webmanifest' || url.pathname.startsWith('/static/');
  if (!shell) return;
  // Network first, so a new build shows up at once; the cache is the offline fallback.
  event.respondWith(
    fetch(request)
      .then((response) => {
        if (response.ok) {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put(request, copy));
        }
        return response;
      })
      .catch(() => caches.match(request).then((hit) => hit || caches.match('/'))),
  );
});
