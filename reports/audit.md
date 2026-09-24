# Audit (task A1)

Date: 2026-09-24. Scope is the code as it stood before this pass, then the parser fixes that failed tests required. No retrieval or generation behavior was changed.

## (a) Test suite

Command: `uv sync` then `uv run pytest -q`.

Before parser fixes: **11 passed, 0 failed, 0 skipped**. `tests/test_real_exports.py` ran (both WhatsApp zips are present); it is skipped only when `chats/*.zip` is missing.

After parser fixes: **18 passed, 0 failed, 0 skipped**. Nine `AmbiguousDateOrder` warnings, one per export parse that contains a date with both fields ≤ 12. That warning is specified.

## (b) Parser gaps (`directions.md` §6)

Checked against synthetic cases and against structural counts from the two exports (no message text recorded here).

| Case | Before | In the two exports | Action |
|---|---|---|---|
| Android 12h, any case of am/pm, with a space or `U+202F` | Parsed | 20,946 headers, all with am/pm | Test only |
| Android 12h glued to the clock (`10:08am`) or dotted (`p.m.`) | Header missed, or timestamp left unparsed | 1 tight am/pm hit (may be inside a body, not a header) | Fixed |
| Android 24h, with and without seconds | Parsed | Not separated from 12h in the count | Test only |
| 2-digit and 4-digit years | Parsed | 20,946 two-digit years, 0 four-digit | Test only |
| iOS `[date, time]` headers | Parsed | 0 bracket headers | Test only |
| Leading `U+200E` / `U+200F` | Header missed, message dropped | 0 of either mark | Fixed |
| `U+202F` before am/pm | Parsed | 20,949 narrow no-break spaces | Test only |
| First date field > 12 → DD/MM | Parsed | 12,198 lines | Test only |
| Second date field > 12 → MM/DD | Timestamp left unparsed | 0 lines | Fixed |
| Both fields ≤ 12 → DD/MM plus a warning | Parsed as DD/MM, no warning | 8,748 lines | Warning added, order unchanged |
| `<This message was edited>` stripped, text kept | Marker kept in the text | 91 markers | Fixed |
| Missed voice/video call with no sender | Already `system` | 0 lines | Test only |
| Location placeholder, contact card omitted, `.vcf` | `.vcf` already media; location and "contact card omitted" stayed text | 7 `.vcf`, 2 `location:` URLs, 0 other location/contact forms | Fixed the forms that stayed text |
| Multiline text bubbles | Appended | 1,217 non-header lines, 0 of them look like a date header | Test only |
| Unicode sender names with no extra colon | Parsed | Not counted | Test only |

Date headers that failed to match: **0**. Non-header lines are continuations (and a few short lines inside bubbles), not a second export format.

Formats the fixtures already used (Android 12h with `U+202F`, multiline, media file, deleted, system encryption line) still parse to the same senders, kinds, and timestamps. `sample_direct.txt` first person message remains `2020-10-20T10:57` / `Thank you`.

Cached indexes are still `INDEX_VERSION` 4, so they keep pre-fix text until the next version bump rebuilds them.

## (c) Live query, prompts, and scoring vs `ARCHITECTURE.md`

These three paths match the architecture doc. They were not changed.

- **Live query.** `Engine.reply()` appends the new user message, keeps the last `LIVE_HISTORY` (24), and searches with that whole blob via `format_messages`. That is what §7 documents. The upgrade plan calls this query dilution; it is current behavior, not doc drift.
- **Scoring.** BM25, then `+ 0.2 * (end_idx / n)`, then persona multipliers `×1.55` / `×1.15` / `×0.35`, then 280-character dedupe, then the recent-reply fallback. Same as §7.
- **Prompts.** Person mode and group mode use the JSON contracts in §8. Voice stats come from `StyleProfile`.

Details the architecture doc does not spell out, and that this task left alone:

- Completion uses `temperature=0.9` and `max_tokens=350`.
- Person burst cap is `round(mean_burst + 0.4)` clamped to 1–4. The doc says the cap comes from `mean_burst`.
- Group mode also triggers when the persona label is `group` or `whole group`, not only `__group__`.
- If the provider returns empty `content`, reasoning text is parsed as a fallback.
- Continuation lines attach only while the current message `kind` is `text`. A caption line under a media or system header is dropped. The doc says continuations append to the current text bubble.

`INDEX_VERSION` is still 4. There is no `session_id`, no split, no stance card, no second retrieval channel, and no candidate filter. Those are later tasks, not audit fixes.
