# TabSynth overview frontend

This Next.js app is the Vercel-compatible overview dashboard. It reads health,
dataset, model, and job data from the FastAPI service on Fly.io. API requests run
in a server component, so `TABSYNTH_API_KEY` is never sent to the browser.

## Local development

```bash
cp .env.example .env.local
npm install
npm run dev
```

Set `TABSYNTH_API_URL` and `TABSYNTH_API_KEY` in `.env.local` before opening
`http://localhost:3000`.

## Vercel

Set the project root directory to `web` and configure the same two environment
variables in the Vercel project settings. Keep the API key server-side; do not
prefix it with `NEXT_PUBLIC_`.
