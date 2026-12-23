# Use the bot

The bot chats with you, sends reminders, asks check-in questions, and keeps notes about you. You can talk to it in two places:

- **Its web page** works without any setup. The text stays between your devices and the phone.
- **Telegram** also notifies you of reminders. It needs a key, and [the setup](#connect-telegram) takes a few minutes.

Both places share your notes and jobs, but each has its own conversation. What you write on the page does not go to Telegram, with one exception: reminders and check-ins arrive in both places, even if you made them on the page.

The bot runs next to the server on an [always-on phone](always-on.md) and uses about 3 MB of memory. Only one person can use it.

## Open the web page

Open `http://ADDRESS:8766`, with the same Tailscale address as the server. Over USB, run `adb forward tcp:8766 tcp:8766` and open <http://127.0.0.1:8766>.

- Write a message, or a [command](#commands) such as `/remind 18:00 call Lan`.
- **Jobs** and **Notes** show what the bot has saved, with buttons to pause or delete.
- **New chat** empties the page. Jobs and notes stay.
- The phone keeps the last 200 messages, so you see the same page on each device.

Without Telegram, you only see a reminder when you open the page.

> The page has no password. Everyone in your Tailscale network can read your notes and jobs there.

## Connect Telegram

The automatic tests pass, but I have not used the bot with the real Telegram yet.

> Telegram can read everything you write to a bot, because bots have no end-to-end encryption. For private subjects, use the web page.

You need the phone connected to the Mac by USB, and a Telegram account.

### Step 1: Create the bot in Telegram

1. Open a chat with [@BotFather](https://t.me/BotFather) and send `/newbot`.
2. Send a name. This is what you see in your chat list.
3. Send a username. It must end in `bot`, for example `lan_pocket_bot`.

BotFather answers with a key that looks like `123456789:AAE...`. Anyone with this key controls the bot, so treat it like a password.

### Step 2: Put the key on the phone

Run this in the repository folder on the Mac:

```sh
tools/phone.sh secret telegram
```

Paste the key and press Enter. Nothing appears while you paste, because the key stays hidden. It goes only to the phone.

After a few seconds the command prints a link:

```
To connect the owner, open https://t.me/lan_pocket_bot?start=...
```

If there is no link, see [Problems](#problems).

### Step 3: Connect your account

Open the link and press **Start**. The bot says hello and lists its commands.

The first person who opens the link owns the bot, so don't share it. The link works once, and the bot ignores everyone else.

### Step 4: Try it

1. Send `/status`. The answer comes at once, because commands don't use the model.
2. Send `Hi, what can you do?`. The first reply can take more than a minute, because the model has to read its instructions. Later replies start sooner.
3. Send `/remind 2m test`. The reminder arrives two minutes later.
4. Send `Remind me every Sunday at 8 pm to plan the week`. The bot shows the job. Press **Confirm** to keep it or **Cancel** to drop it.

The bot now starts by itself each time the phone restarts.

## Commands

Commands also work while the model writes, and when the server is down.

| Command | Result |
|---|---|
| `/remind 18:00 call Lan` | A reminder |
| `/checkin weekdays 21:00 What did you complete today?` | A question at a fixed time. Reply to it, and the bot saves your answer. |
| `/jobs` | Show, pause, and delete jobs |
| `/notes` | Show and delete what the bot remembers about you |
| `/status` | Engine, speed, battery, and heat |
| `/new` | A new conversation |

A time can be `18:00`, `20m`, `2h`, `2027-01-31 18:00`, `daily 07:00`, `weekdays 08:15`, `weekly mon,fri 18:00`, or `every 2h`.

- A chat reply appears word by word. **Stop** ends it.
- If the phone was off when a job was due, the bot sends it once after the start, with the planned time.
- The bot warns you if the phone has no power for 2 minutes, if the battery is below 30% or above 45 °C, or if the server does not answer for 5 minutes. If your router loses power too, a Telegram message arrives only when the network is back.

## How long a conversation can be

In Telegram, the bot remembers about 3,000 tokens, or roughly 20 short questions with their answers. On the web page it remembers about 8,000. The instructions of the bot use 600 of these tokens.

| Limit | What happens |
|---|---|
| The conversation passes 3,000 tokens, or 8,000 on the page | The bot keeps only the last 4 messages, yours and its own. It tells you, and the next reply takes longer. |
| You write nothing in Telegram for 2 hours | Your next message there starts a new conversation. The page waits for **New chat**. |
| The bot starts again, for example after an update | It keeps the messages on the page, but it no longer knows them |
| A reply reaches 400 tokens, about 300 words, or 1,500 on the page | The reply stops. Ask the bot to continue. |

The limits are low because the phone reads only 15 to 20 tokens per second. If it has to read 3,000 tokens again, you wait about 3 minutes.

To keep a fact for longer, write "Remember that ...". The bot saves it as a note and uses it from the next conversation on. All notes together can have 1,200 characters.

For a longer conversation, or to let the model think first, use the chat page of the server on port 8765. One chat there can have 16,384 tokens, about 12,000 English words. That page knows nothing about your notes and jobs.

## Settings

`tools/phone.sh update` writes `config.json` in `/data/local/tmp/pocket-moe/bot` with the time zone of your Mac. The bot does not know summer time, so change `utc_offset` yourself when the clocks change.

| Field | Default |
|---|---|
| `utc_offset` | `+00:00` |
| `name_servers` | `["1.1.1.1", "8.8.8.8"]` |
| `engine` | `http://127.0.0.1:8765` |

## Problems

**The web page does not open.** Run `tools/phone.sh update`, restart the phone, and wait about 3 minutes. Use the address and not the device name. If that does not help, read the log below.

**The Telegram setup prints no link.** Read the log:

```sh
adb shell cat /data/local/tmp/pocket-moe/bot/bot.log
```

- If there is no log, the boot script on the phone is older than the bot. Run `tools/phone.sh update`, restart the phone, and look again after about 3 minutes.
- If the log says `cannot get messages`, the key is wrong or the phone has no internet. Copy the key again and repeat step 2.

**The bot says that the engine gives no reply.** Send `/status`. If the engine does not answer, wait a minute, because the phone starts the server again after a crash. If that does not help, read `server.log` in `/data/local/tmp/pocket-moe`.

**Someone else has the key.** Send `/revoke` to @BotFather to get a new key, then repeat step 2. You stay the owner, and your jobs and notes stay too.

## What it cannot do yet

The bot has no web search, email, weather, or reports. If you ask what it can do, it sometimes claims these anyway. The [bot design](../specs/2026-12-22-bot-design.md) describes what comes next.
