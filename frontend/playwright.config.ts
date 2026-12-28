import { defineConfig } from '@playwright/test'

// End-to-end: a real browser against the whole stack (page, API, queue, worker, models, storage).
// Start it first: docker compose up -d --build (from the repo root), then: npm run e2e
export default defineConfig({
  testDir: './e2e',
  timeout: 3 * 60_000,          // the first analyze waits for the worker to load three models
  expect: { timeout: 90_000 },
  retries: 0,
  use: {
    baseURL: process.env.E2E_BASE_URL ?? 'http://localhost:8000',
    trace: 'retain-on-failure',  // a step-by-step replay of any failed run, in test-results/
  },
})
