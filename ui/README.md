# OrgMemory UI

React + Vite + TypeScript. The build goes to `src/orgmemory/app/web/` and is committed, so the API
(and the Docker image) serves it without Node.

```bash
cd ui
npm ci
npm run dev      # http://localhost:5173, API calls proxied to http://127.0.0.1:8000
npm test         # SSE parser, word diff, strings in both languages
npm run build    # type-check, then write ../src/orgmemory/app/web/
```

Demo links: `/?q=<question>&persona=<id>` asks at once; `/?view=access` opens the access check.
Conversations are kept in the browser (localStorage), one list per persona; nothing is sent to the
server except the question.
