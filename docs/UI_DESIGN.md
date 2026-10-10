# Full Sight interface

The October 2026 refresh uses a restrained emerald identity, light surfaces,
consistent spacing, semantic controls, and a shared shell for English and Arabic.
It adapts enterprise design guidance rather than copying a product screen.

References reviewed:

- [Google Material foundations](https://m3.material.io/foundations/): common layout,
  accessible foundations and shared tokens.
- [Atlassian spacing](https://atlassian.design/foundations/spacing): predictable
  spacing between related and unrelated content.
- [IBM Carbon empty states](https://www.carbondesignsystem.com/building-blocks/core/patterns/empty-states):
  explain missing content and provide a useful next action.
- [Google Meet homepage](https://support.google.com/meet/answer/17302648): organizing
  upcoming meetings and preparation in a meeting workspace.

## Implemented

- Grouped navigation, active location, responsive mobile menu, account controls,
  interface language and a periodically refreshed API connection indicator.
- Dashboard with real meeting counts, status filters, title/organizer/location
  search, clear meeting cards, loading placeholders, retry and empty states.
- Consistent panels, fields, status badges, buttons, focus indicators and reduced
  motion handling. No chart data or meetings are fabricated in the application.
- Page headings for calendar, teams and administration, a linked guide contents
  list, and meeting-room links to presentation, agenda and summary sections.
- Updated sign-in layout and scheduling dialog, including Escape and Tab handling.
- Arabic direction, localized meeting-card dates, and scrollable account tables
  on small screens.

## Verification

TypeScript, ESLint and the Webpack production build pass. Browser checks use an
isolated browser context with intercepted test API data; they do not create or
modify real accounts or meetings. Desktop and 390px mobile layouts, Arabic RTL,
search, status filters, schedule opening/cancellation and page navigation are
checked. Screenshots are reviewed separately. These are UI checks, not a new
end-to-end validation of recording, indexing or model output quality.

The local port 3000 can serve the production build with `npm run start` from
`frontend`. Rebuild with `npm run build -- --webpack` and restart after source
changes. `npm run dev -- --webpack` is available for development, but this
session's development HMR connection was unreliable.
