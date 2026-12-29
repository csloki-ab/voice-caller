# voice-caller

> **Note (December 2026):** the scheduling and request side of this project has since been migrated
> to a new setup, and that code is private. This repo is only the phone agent.

An outbound voice agent that phones restaurants and works out what the kitchen can actually make
against a strict diet. It dials during local business hours, holds a real conversation with whoever
picks up, and returns what is safe to order and why.

Pipeline: **Twilio ⇄ Deepgram (STT) → Claude → ElevenLabs (TTS) ⇄ Twilio**, built on
[Pipecat](https://github.com/pipecat-ai/pipecat) and running on Railway.

It started on Retell and was rebuilt self-hosted to own the whole media path, which removed a
one-way-audio problem introduced by the hosted SBC.

## What was actually hard

Not the integration. Turn-taking.

- Pipecat's default lets any 200ms of speech interrupt the bot, so a breath or a bit of kitchen
  noise would cut the agent off mid-greeting and end the call. The interrupt bar is now three words
  on interim transcripts, which still reacts in ~300-600ms but filters backchannels and echo.
- A first-speech mute guarantees the opening greeting plays to completion.
- The system prompt was trimmed from ~4,200 tokens to ~950 after reading real call transcripts:
  most of the instructions were solving for failure modes that never occurred. It has since grown
  back as genuine ones appeared.
- TTS is swappable from an env var (`TTS_PROVIDER`), so ElevenLabs, Deepgram Aura-2, Rime, and
  Cartesia can be A/B tested on live calls without a code change. Voice is mapped per cuisine, since
  the default voice anglicised Indian dish names that `eleven_multilingual_v2` renders natively.

## Files

- `bot.py` - the Pipecat pipeline; loads `prompt.txt` and injects per-call context
- `prompt.txt` - the dietary-inquiry prompt (used unless `mode` is `general`)
- `prompt_general.txt` - the general-purpose prompt: calls any business with an owner-approved `call_goal` (`"mode": "general"` on `/dialout`; `restaurant_name` is the business name)
- `server.py` - FastAPI: `POST /dialout` starts a call, `POST /twiml` is the Twilio callback, `WS /ws` carries media
- `server_utils.py` - Twilio call and TwiML helpers, plus the per-call context store. `/dialout` keeps each call's context (goal, notes, ...) in process memory, keyed by the call signature, and the `/twiml` URL and `<Stream>` parameters carry only `row_id`, `ts` and `sig`. **Run exactly one replica:** with two, Twilio could reach the one that never saw the `/dialout`. A restart between dialling and the answer loses the context, and the callee hears a one-line apology instead.
- `pyproject.toml`, `Dockerfile`, `env.example`

## Configuration

See `env.example`. You need a Deepgram key, an Anthropic key, an ElevenLabs key and voice id, and
Twilio credentials plus a purchased number. Secrets go in the host's environment panel, never in the
repo.

- Recording: dietary calls are recorded (`CALL_RECORDING`, default on). General calls are not,
  unless `CALL_RECORDING_GENERAL=on`, because two-party-consent states need everyone's consent.
- `CALL_OUTCOME_SUMMARY` (default on): when a call ends, one short Anthropic call
  (`ANTHROPIC_MODEL`) writes a few sentences on the outcome, sent with the transcript.

## Deploy

1. Push to a GitHub repo, or run `railway up` from the Railway CLI
2. In Railway, create a project from the repo and add every variable from `env.example`
3. Railway builds from the `Dockerfile` and returns a public HTTPS/`wss` URL
4. Set `LOCAL_SERVER_URL` to that URL and redeploy

## Place a call

`/dialout` needs the `X-Dialout-Secret` header (the server will not boot without
`DIALOUT_SECRET`). It only dials US/Canada numbers unless `ALLOWED_DIAL_PREFIXES`
says otherwise, caps itself at `MAX_CALLS_PER_HOUR` (default 8), and always calls
from `TWILIO_FROM_NUMBER`. Add `"dry_run": true` to check everything without dialing.

```bash
curl -X POST "$LOCAL_SERVER_URL/dialout" \
  -H "Content-Type: application/json" \
  -H "X-Dialout-Secret: $DIALOUT_SECRET" \
  -d '{
    "to_number": "+15550000000",
    "restaurant_name": "Example Kitchen",
    "cuisine": "Middle Eastern build-your-own",
    "call_notes": "Caller is vegan and cannot have onion or garlic in any form. Ask about falafel and hummus (made fresh, without garlic?), fried eggplant, and an allium-free build-your-own plate."
  }'
```

## Note on Pipecat versions

Pipecat's import paths move between releases. If a build or run fails on an import such as
`PipelineWorker`, `LLMContext`, or an `ElevenLabsTTSService` parameter, pin the installed version
and adjust those few lines.
