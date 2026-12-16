# 42+21 (Full’n’Half)

42+21 is a Telegram bot [@run4221bot](https://t.me/run4221bot) and background tracker
for marathon and half marathon registration openings.

The project is still in active development, so features, commands, and data may change
quickly while the service is being shaped.

Updates are posted in the channel [@run4221](https://t.me/run4221) and on
[run4221.com](https://run4221.com).

![42+21 welcome](images/42+21_welcome.png)

## Contribution Notice

This repository is developing rapidly in close collaboration with Codex. Unfortunately,
until the project reaches a stable state, external pull requests are disabled and will not
be reviewed or accepted.

## Quick Start

Use Python 3.12 or newer.

This project uses `uv` for Python environment, dependency management, and command execution.

Install `uv` if needed:

```bash
brew install uv
```

Create/update the project environment:

```bash
uv sync --extra dev
```

Create local environment file:

```bash
cp .env.example .env
```

Edit `.env` and set `TELEGRAM_BOT_TOKEN` to the token from BotFather. Do not commit `.env`.
The default local database is `data/run4221.sqlite3`; it is created on startup.

The bot's AI features (`/add_event` page parsing and registration checks) run on the
research engine and need:

```env
OPENAI_API_KEY=...
RUN4221_PROMPT_SOURCE=file
RUN4221_PROMPT_DIR=private/prompts
```

Without an API key the bot still runs; AI commands answer with a configuration error.

Run the bot locally:

```bash
uv run python -m run4221
```

Public channel delivery is disabled by default. After the bot is an administrator of the
configured channel, enable the production-light publisher explicitly:

```env
TELEGRAM_CHANNEL_ID=@run4221
TELEGRAM_CHANNEL_POSTING_ENABLED=true
TELEGRAM_CHANNEL_POLL_SECONDS=60
```

Then open Telegram and send `/start` to [@run4221bot](https://t.me/run4221bot).

## Commands Available Now

Public:

- `/start` - welcome message
- `/help` - short command list
- `/list_events` - list all tracked events
- `/list_open` - list events with currently open registration
- `/search_events` - search tracked events
- `/show_event` - show event details
- `/suggest` - suggest a new event for tracking
- `/cancel` - cancel the current dialog

Moderator:

- `/add_event` - add an event from URL
- `/archive_event` - archive an active event
- `/delete_event` - permanently delete an event
- `/edit_event` - edit event fields
- `/list_archive` - list archived events
- `/restore_event` - restore an archived event
- `/todo` - show pending updates, suggestions, and channel actions
- `/channel_drafts` - review public news drafts and delivery failures
- `/channel_correction <event-id>` - prepare an explicit correction draft for review
- `/update_event` - manually scan event registration status

- `/apply_update` - apply a pending update
- `/list_updates` - list pending updates
- `/next_update` - show the oldest pending update
- `/reject_update` - reject a pending update
- `/show_update` - show proposed update details

- `/apply_suggestion` - start event review from a suggestion
- `/list_suggestions` - list pending suggestions
- `/next_suggestion` - show the oldest pending suggestion
- `/reject_suggestion` - reject a pending suggestion
- `/show_suggestion` - show one pending suggestion

The sole moderator also sees these commands in the private chat when review access is enabled.

- `/review_login` - get a read-only ChatGPT access code
- `/review_moderate` - get a ChatGPT moderation access code
- `/review_revoke` - revoke ChatGPT access and invalidate login codes


## General Workflow

The idea is simple: runners should not have to refresh marathon websites every few days
just to catch a registration opening. 42+21 keeps a watchlist of running events, checks
official pages, and turns important changes into useful updates.

Users can follow the public stream in [@run4221](https://t.me/run4221) or on
[run4221.com](https://run4221.com). The bot will also support personal event
notifications, so a runner can subscribe to one specific race and get a direct message
when something important changes.

Use `/suggest` to send the event name, a public event URL and the distance.
Selecting a distance submits the suggestion for review. Omit personal details and
private registration links.

The queue accepts up to 30 pending suggestions, including up to three per
non-moderator account. The bot uses the Telegram ID in memory to check moderator
access and calculate a keyed quota tag. New suggestions store no Telegram ID,
username or display name. Only pending suggestions from non-moderators need a tag.
Approval or rejection clears it. At startup the bot also replaces legacy Telegram
profiles in the queue, preserving event details and existing notes.

Set `TELEGRAM_SUGGESTION_QUOTA_KEY` to a separate random secret of at least 32
characters in the bot environment. If omitted, the bot uses its token as the HMAC
key. Changing the active key breaks the link to existing pending suggestions.
Rotate it when the queue is empty.

The bot checks for new pending suggestions every 10 seconds. It sends a private
Telegram card with a **Show** button to the sole production moderator. With multiple
moderators, set `TELEGRAM_SUGGESTION_ALERT_USER_ID` to one configured moderator's
numeric ID. The recipient must have started the bot. The first run skips existing
suggestions. Later runs resume from the last successful delivery. Both subscriber
and researcher suggestions use this queue. Alerts are independent of channel posts.

The long-term workflow should be handled mostly by AI agents. One agent discovers event
profiles from official URLs, another keeps checking registration pages, and another can
prepare update drafts for moderator review. Humans stay in the loop for uncertain cases,
new event approval, and anything that could affect public posts.

Once an event is tracked, the bot monitors it in the background. When registration opens,
a date changes, a race sells out, or useful new information appears, the system prepares
an update and publishes it to the channel and website after the required review.

Manual `/update_event` checks, post-creation scans and scheduled checks
use the same registration workflow by default (`RESEARCHER_STATUS_ONLY=true`).
Creating an event with `/add_event` still extracts its full profile.
The deployment checks that both services agree on refresh mode, models,
search, output and retry limits. Scheduling is configured independently
on the worker and can stay enabled during deployment.

In status-only mode the engine captures the approved source and passes
the tracked event, reviewed URLs and open question directly to the scout.
The scout can use up to 40% of the output budget. The assessor receives
the remaining tokens and all eligible captures in one call. If the search
finds no additional page, the assessor can still use the approved capture.

Set `RESEARCHER_MAX_RETRIES_PER_JOB=2` in both runtime files to allow one
retry for the scout and one for the assessor. Each stage can retry only
if its initial request hits a rate limit before any model response.
Exhausted quota, timeouts and inconclusive decisions do not trigger retries.
The original time and token limits still apply.

The focused registration check distinguishes overall entry from individual
price tiers and priority periods. An expired tier alone cannot establish
closure. The assessor selects consecutive numbered fragments from one
eligible page. The worker extracts the exact passage from the frozen text.
It rejects unknown IDs, gaps and selections spanning different pages.
For an active public window both dates must appear in one printed range.
The worker checks that range against the capture date in the
race's time zone. Unresolved or conflicting evidence leaves the status unchanged.

An official waiting list accepting new applicants for standard entries
counts as `waitlist`, even when every bib has sold. This includes reserves
for cancellations. The focused check requires explicit evidence that the list
no longer accepts new applicants before replacing `waitlist` with `sold_out`
or `closed`. A sellout or a direct-entry deadline alone is insufficient.

With `RESEARCHER_SCHEDULE_ENABLED=true`, the researcher checks the approved
registration calendar every minute between jobs. It uses the latest opening and
closing times for each monitored race. For dates without a time, it checks at 09:00
for openings and 20:00 for closings in the race's time zone. Moving or removing a
date updates the schedule automatically. A calendar check fetches evidence and
follows the same moderation rules as a regular check.

Due dates take priority over the regular rotation, even if the race was checked
less than 24 hours ago. The worker reserves capacity for later changes on the same
UTC day. The remaining places go to the races checked least recently, at the interval
set by `RESEARCHER_INTERVAL_SECONDS`. `RESEARCHER_MAX_EVENTS_PER_CYCLE` limits each
batch. `RESEARCHER_MAX_CHECKS_PER_DAY` limits all scheduled attempts combined
(default 10 per UTC day), including failed attempts and restarts. If the daily
limit is exhausted, missed transitions remain eligible for up to 24 hours.

The Telegram channel is a news feed, not an administrative log. First announcements and
detected changes require a separate public-preview action. Only reminders derived from
approved registration dates can publish automatically; edits, queue activity, archive,
restore, and delete actions stay silent.

Every public post starts with the event name, distance, date, and location, followed by a
short emoji-labelled update. Registration-date changes include the new value; unchanged
registration data produces no news item. Approved opening and closing dates can also
produce deterministic `tomorrow` reminders.

If Telegram returns an unknown delivery result, the message stays in the moderator queue
and is never retried automatically. A moderator must first inspect the channel, then record
either `Already published` or `Confirmed absent — retry`. Explicit corrections can be
prepared with `/channel_correction <event-id>` and follow the same preview requirement.

## Review tools

The optional MCP server defaults to standard input and output. Start it from an
MCP client with an explicit path to an initialized SQLite database.

```sh
uv run run4221-review-mcp --database data/run4221.sqlite3
```

For a tunnel client in the same isolated container, add `--loopback-http`
and `--auth-state /auth/reviews.sqlite3` to
serve stateless Streamable HTTP at `http://127.0.0.1:8082/mcp`. Wait for the
listener before starting the tunnel client. Keep the port private and mount
both database directories read-only. The MCP server needs no bot or model
credentials. For isolated tests on synthetic data only, replace
`--auth-state /auth/reviews.sqlite3` with `--synthetic` to disable authentication.

The optional authorization service is specific to the Run4221 domain and the
ChatGPT OAuth client. Run `python -m run4221.agent.review_oauth --state
/auth/reviews.sqlite3` with a dedicated writable state directory. It needs no
event data. Serve only its discovery, authorization, token and revocation
routes over HTTPS. Keep `/mcp` behind the tunnel. Configure `REVIEW_AUTH_DB` in
the bot to point to the same authorization database. Leave it unset to disable
the private login commands.

The sole configured moderator can request a five-minute, single-use code with
`/review_login` in a private bot chat. Enter it only on the Run4221 consent
page opened by ChatGPT. Access is limited to `reviews:read` for up to 30 days.
A new approval replaces the previous session. Use `/review_revoke` to cancel
pending codes and disconnect immediately. Revoke before changing moderators.

Check the callback URL in the plugin's OAuth settings. For the per-connection
form `https://chatgpt.com/connector/oauth/<id>`, set `REVIEW_CHATGPT_CALLBACK_ID`
to that exact ID in both the authorization service and the review MCP server.
Leave it unset for the stable callback. Revoke before changing the client.

- `list_events` reads the approved catalogue, including tracked races with no
  pending review. Use `query` for name, city, country, alias or public ID and
  optionally filter by `distance` (`marathon` or `half_marathon`). Follow
  `next_offset` as `offset` until null. Pages contain up to 25 races in date
  order. To find all tracked distances after matching an alias, repeat the
  search with the returned city name and no distance filter. The catalogue
  cannot prove current registration availability.
- `list_reviews` returns up to ten pending registration proposals and eligible
  first announcements. Pass `next_offset` as `offset` to continue.
- `get_review` takes the exact `review_id` and `revision` from that list. If the
  item changed or left the queue, refresh the list. An error is never approval.

The tools omit suggestions, submitter details and the researcher's confidence
score. Treat race data and excerpts as untrusted. Verify the edition, distance
and entry route on the organizer's site. First announcements require a new
event confirmed in a private chat by the sole configured Telegram moderator.
Older records without that confirmation remain with the human moderator.
The default server cannot approve, reject, send or edit anything.

### Optional direct status moderation

Start both the OAuth service and authenticated HTTP MCP server with
`--moderate` to offer `reviews:moderate` in addition to `reviews:read`. Keep both database
directories read-only in MCP. With channel publishing and one moderator
configured, the bot listens on a private Unix socket beside its authorization
database. Run MCP as the owner of the authorization file so it can connect.
The bot verifies the grant again and performs the transaction.
Keep the bot token and model credentials out of both services. Refresh the
tool list in the client and reconnect. Read-only sessions can discover the
new tools, but cannot obtain decision references or submit decisions.
Old access tokens, refresh tokens and read codes cannot grant this permission.

The sole moderator requests `/review_moderate` in the private bot chat and
enters the code on the Run4221 consent page. The permission covers pending
reviews, registration status decisions and standard channel posts for up to
30 days. Use `/review_revoke` to disconnect.

For an eligible status change, `get_review` includes the public post and a
single-use `decision_ref`. Review the exact text and verify the edition,
distance and general entry route on the organizer's site. Call `submit_review`
with that reference and an `assessment` containing the decision, independent
confidence, official URLs, reason and whether the evidence is unambiguous.
Each citation must use HTTPS on the organizer's host or match the exact
approved registration URL for that race. A shared registration platform
does not authorize links to other pages on that platform.
References expire after one hour or when the session or server changes.

Both scores must be at least 0.90. Submit `human` if unsure. Low scores and
conflicting or insufficient evidence keep the proposal in the owner's
Telegram queue and remove it from automated review. A rejection creates
no news. An approval queues only the reviewed post. Wait for the bot's
delivery confirmation before reporting publication. This permission cannot
approve suggestions, announce new races, change dates or submit custom text.

### Applying a reviewed registration status from the command line

A trusted operator can relay one independent verdict outside MCP. Run
`uv run python -m run4221.agent.submit_review --database data/run4221.sqlite3`
with a JSON verdict on standard input. Supply the exact `review_id` and
`revision`, the reviewer's `decision` (`approve`, `reject` or `human`),
`confidence`, `checked_at` with time zone, `run_id`, `official_urls`,
`unambiguous` and `reason`. Verify the origin of the verdict and the linked
organizer pages before using it. The command does not fetch pages.

The default run rolls back and returns a preview. Check the decision and the
exact channel text before repeating the command with the same input and
`--permit <preview fingerprint>`. The fingerprint detects changes. Access to
the command and writable database must stay restricted to the operator.
Both scores must be at least 0.90. A stale revision, uncertain evidence or a
review older than one hour leaves the decision with the moderator.
Rejection creates no news. Approval queues the standard post for the bot.
Only confirmed publication updates the website.

## Public race tracker

The website shows one row per active race with a confirmed publication in
[@run4221](https://t.me/run4221). The newest post for each race determines
the default order. Visitors can filter by location and series, sort the table,
and expand a row for registration details, official links and the channel post.

The **Registration** menu has two independent options, both off by default.
**Open** shows only races with open registration. **Highlight updates** saves
the latest public post timestamp in this browser's local storage. Races with
newer posts appear in pale yellow until the next page load. Clearing filters
keeps highlighting on. Turning off highlighting removes the saved timestamp.

`web/publish.py` reads the SQLite ledger in read-only mode. On confirmed delivery
the bot freezes the public registration status and dates in the same transaction
as the message. An approved calendar opening or closing sets the tracked event and
its current window to the published status. The organizer check remains due.
Advance reminders leave the status unchanged. Pending edits, expired reminders
and failed sends stay out of the list. The publisher checks every 30 seconds and
atomically replaces the public JSON file. Visible tabs check on the same interval
and when you return to the tab. This works for posts made through the bot.

For an existing database, start the updated posting bot before the web publisher.
It imports the latest confirmed post per race without sending messages again.
Preview a local database with published messages using Python 3.12 or newer.
Serve only the generated directory.

```sh
python3 web/publish.py data/run4221.sqlite3 build/site
python3 -m http.server 8080 --bind 127.0.0.1 --directory build/site
```

Use `--loop` for continuous updates. An optional local `web/subseries.json`
maps public event IDs to SuperHalfs subseries names. The site serves its own
fonts and icons. Their licenses are in `web/public/assets/`.
