# Frontend audit and handover update

Date: 2026-12-21

## Changes

- Replaced the dark gradient/emoji dashboard with a restrained assessment desk:
  white navigation rail, neutral canvas, compact type, muted green/blue accents,
  responsive workflow cards, and an explicit human-review policy.
- Removed unsupported overview claims about dual processing tracks, RAG
  collections, 200+ make/model/year classes, and unverified decision features.
- Replaced generic module descriptions with current runtime responsibilities
  and limitations.
- Removed the development benchmark and M3 model-playground routes from the
  production interface. Their source files are removed from `main` and retained
  on the research archive branch.
- Added live backend health state to the navigation. The primary assessment
  view still renders only the API response and states when human review is
  required. The report UI no longer displays a model `APPROVED`/`REJECTED`
  token as an insurance decision.
- Removed the external Google Fonts stylesheet request. The system font stack
  keeps the interface usable without a third-party font CDN.

## Verification

- `npm run lint`: passed.
- `npm run build` (`tsc -b && vite build`): passed; emitted 277.28 kB JavaScript
  and 33.18 kB CSS before gzip.
- Cross-platform CI passed frontend lint/build on Linux, Windows, and macOS in
  run `50660117457`.

## Remaining work

- No browser automation, screenshot comparison, or full accessibility audit is
  configured yet.
- The real API upload-to-report flow has not been exercised from a browser on
  Windows/macOS. Existing CI starts the backend and checks health only.
- Some detailed module panels still expose raw diagnostic JSON and research
  terminology. These should be reviewed before a production-facing deployment.
- Mobile layout is implemented with responsive CSS but has not been tested on
  physical devices or browser emulation.
