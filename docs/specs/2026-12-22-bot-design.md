# pocket-moe bot design

Date: 2026-12-22. Status: approved by the owner. License: MIT.

## 1. Intent

The owner wants a personal bot on the same phone as the engine. The owner talks to it in Telegram.
The bot checks email, writes reports, checks in at fixed times, and runs other jobs that the owner registers.
The model runs on the phone, so no company that sells an AI service gets the text.

The phone is slow, but it is always on. So the bot does most of its work before the owner needs the result.

### Goals

- Answer messages in Telegram, and show the text while the model writes it.
- Run jobs at the correct time, also after a restart.
- Show only the email that needs the owner, in a few lines.
- Search the web, and read a page that the owner sends.
- Let the owner use the chat page of the engine at the same time.
- Work with any server that has the same chat API, because the owner plans to publish the repository.

### Non-goals

- Good Vietnamese. The bot works in English.
- More than one owner, or group chats
- Changes to email: the bot does not send, move, or delete it
- Shell commands, payments, and control of other devices
- Voice and pictures

### Failure conditions

The design fails if one of these occurs:

- Text from an email or a web page makes the bot do an action.
- A person other than the owner gets an answer.
- The owner cannot trust that a reminder arrives.
- A job makes the owner wait more than some seconds for the start of a chat reply.

## 2. Facts

### Tests on the phone, 2026-12-22

A static Rust program ran on the phone as user 2000, without the Android interface.

| Test | Result |
|---|---|
| HTTPS to Telegram | The server answered after 1.7 s |
| HTTPS to the search service Tavily | The server answered after 0.8 s |
| Name lookup of the system | Fails, because Android has no `/etc/resolv.conf` |
| Own name lookup, UDP to `1.1.1.1` | Works |
| Memory of the program | 2.8 MB |
| Size of the program | 2.9 MB |

The program used `ureq`, `rustls`, and `rustls-graviola`. This set needs no C compiler.
The libraries `ring` and `aws-lc-rs` did not build with the tools on the Mac.

### Speed of the model

The bot turns thinking off. The engine writes about 4 tokens/s. It reads about 7 to 9 tokens/s of new text, and less for a short text.
The table shows calculated times, not measured times.

| Work | New text | Reply | Time |
|---|---|---|---|
| Short chat message | 30 tokens | 60 tokens | 20 s |
| One email | 400 tokens | 50 tokens | 70 s |
| 15 emails | | | 18 min |
| Answer from a web search | 450 tokens | 80 tokens | 85 s |
| Web page of 1,500 tokens | 1,500 tokens | 120 tokens | 4 min |

These times decide the design. The bot limits each text, and it starts a report before the time of its delivery.

### External services

- Telegram keeps a new message for a maximum of 24 hours until the bot gets it. A message has a maximum of 4,096 characters. In one chat, a bot must not send more than one message each second. ([API](https://core.telegram.org/bots/api), [FAQ](https://core.telegram.org/bots/faq))
- Telegram has end-to-end encryption only in secret chats between two persons. A bot cannot use them, so Telegram can read all text of the bot. This item is general knowledge. The two pages above do not state it.
- Tavily gives 1,000 credits each month and needs no payment card. A basic search costs 1 credit. ([Prices](https://docs.tavily.com/documentation/api-credits))
- The Gmail API has the read-only permission `gmail.readonly`. If the Google project has the status "Testing", the permission ends after 7 days. ([Google](https://developers.google.com/identity/protocols/oauth2))
- An app password for Gmail has no read-only form on the [help page](https://support.google.com/accounts/answer/185833), and Google does not recommend it.

## 3. Approaches

| Approach | Advantage | Disadvantage |
|---|---|---|
| **A. Own Rust program in the same repository** | 3 MB of memory, no runtime, tested on the phone | All connectors are new code |
| B. An available bot program in Node.js or Python | Many connectors | Needs Termux or a chroot. Long system prompts take minutes on this phone. |
| C. Bot code in the engine | One program | A fault in the bot stops the engine. All users of the engine get the bot. |

The author recommends approach A. The bot is a second package, `bot/`, and its program is `pocket-bot`.
It uses the engine only through the HTTP API.

## 4. Functions

| Function | How the owner uses it | Uses the model | Phase |
|---|---|---|---|
| Chat | Any text, `/new` | Yes | 1 |
| Notes | "Remember that ...", `/notes` | Yes | 1 |
| Reminder | "Remind me at 6 pm to call Lan", or `/remind 18:00 call Lan` | Only for free text | 1 |
| Check-in | The bot asks a question at a fixed time and keeps the answer | No | 1 |
| Jobs | `/jobs` shows, pauses, starts, and deletes jobs | No | 1 |
| Status and warnings | `/status`. The bot sends a warning about heat, a low battery, no power, or a stopped engine. | No | 1 |
| Web search | A question, or `/search text` | Yes | 2 |
| Read a page | Send a link | Yes | 2 |
| Email | `/mail`, or a job | Yes | 3 |
| Daily report | A job with more than one source | Yes | 4 |
| Weekly report | A job that uses the check-in answers | Yes | 4 |
| Page watch | "Tell me when this page changes" | No | 4 |

The owner asked for chat, email, reports, check-in, jobs, and web search. The author added status, page reading, and page watch.

### Sources of a report

| Source | Data | Key |
|---|---|---|
| `mail` | New email | Google permission |
| `checkins` | Answers of the owner | None |
| `weather` | Open-Meteo | None |
| `feed` | News from RSS or Atom addresses | None |
| `calendar` | The private ICS address of a calendar, read only | The address is a secret |
| `search` | A fixed web search | Tavily |

### Not now

| Idea | Reason |
|---|---|
| Voice messages | A speech model needs memory that the expert cache uses |
| Send or answer email | Needs write permission. A wrong action has a high cost. |
| Many tool steps for one question | Each step takes 30 to 90 s |
| Search in all notes and documents | Needs a second model. Build it after the owner has enough data. |
| Home devices | The owner named no device |

## 5. Design

### 5.1 Parts

| Module of `bot/` | Function |
|---|---|
| `net` | HTTPS and name lookup |
| `telegram` | Gets messages, sends messages and buttons |
| `model` | Sends a request to the engine and reads the stream |
| `chat` | Keeps the history, runs tools |
| `jobs` | Keeps jobs, calculates the next time, starts them |
| `sources` | One file for each source |
| `store` | Reads and writes the files |

One thread gets messages, one answers them with the model, and one runs jobs. So a command works while the model writes. The program uses no async runtime.

### 5.2 Chat

- The system prompt has the instructions and the tools. It is always the same text, so the engine reads it only one time.
- The current time is in the message of the owner, not in the system prompt. A change of the system prompt makes the engine read it again.
- The notes of the owner are at the end of the system prompt, with a maximum of 300 tokens. A new note is in use from the next conversation.
- A conversation ends after `/new`, or after 2 hours without a message.
- After 3,000 tokens, the bot keeps only the last 4 messages. The next reply then takes longer, and the bot tells the owner.
- The bot shows the text during the reply with `sendMessageDraft`. If this method does not work well, it changes one message every 3 seconds.

### 5.3 Tools

| Tool | Arguments | Result |
|---|---|---|
| `web_search` | `query` | The bot searches, and a second request writes the answer |
| `create_job` | `kind`, `schedule`, `text` | The bot shows the job with the buttons Confirm and Cancel |
| `check_mail` | None | Starts the email job |
| `save_note` | `text` | The bot shows the note with the button Delete |

- One message of the owner permits one tool call. The second request has no tools.
- Code checks all arguments. An incorrect argument gives a clear message to the owner, not a second try of the model.
- Each tool also has a command. So a function continues to work when the model selects the wrong tool.

### 5.4 Jobs

A job has these fields:

```json
{"id": 7, "kind": "report", "schedule": "daily 07:00", "sources": ["mail", "weather"],
 "text": "Morning report", "paused": false, "next": "2026-12-23T07:00:00+07:00"}
```

- The kinds are `remind`, `checkin`, `report`, and `watch`.
- A schedule is `once 2026-12-24 18:00`, `daily 07:00`, `weekly mon,fri 18:00`, or `every 30m`. The minimum interval is 15 minutes.
- The configuration has a fixed time offset, such as `+07:00`. Summer time is out of scope.
- The owner must confirm a job that the model made. The card shows the next time that the job runs.
- A reminder, a check-in, and a watch do not use the model. They work when the engine does not.
- A report starts early. The bot uses the duration of the last run plus 10 minutes. The first run starts 45 minutes early.
- If the phone was off at the time of a job, the bot runs the job one time after the start. The message shows the planned time.
- If a source fails, the report continues and names that source.

### 5.5 Turns of the engine

The engine makes one reply at a time. Without a rule, one email can block a chat for 70 s.

- During a job, the bot reads `/status` each second. If a chat waits, the bot stops the request of the job and does that step again later.
- A job does not start a step in the 60 s after a message of the owner in Telegram.
- After 3 stops of the same step, the job completes that step without a stop.

The engine also needs one change. It keeps 4 chats, and each email looks like a new chat. So 4 emails remove all chats of the owner from memory.
A request gets the new field `"keep_chat": false`. The engine then gives the place of this chat to the next new chat. Thus all emails together use only one place.

### 5.6 Web

- The bot asks Tavily for 3 results with one part of about 500 characters each.
- Code writes the list of sources below the answer. The model does not write addresses.
- Below the answer, each source has a button Read.
- The bot reads a page only if the owner sends its address or pushes a button. The model cannot open an address.
- The bot refuses private addresses, such as the home network and Tailscale. It checks the address after the name lookup and after each redirection.
- It reads a maximum of 1 MB, removes the HTML, and gives the first 1,500 tokens to the model. The answer tells the owner if the page was longer.
- Tavily gets the search text. The `/search` reply and the setup text state this.

### 5.7 Email

- The bot uses the Gmail API with `gmail.readonly`. So a fault in the bot cannot change or send email.
- It gets unread email since the last run, from the inbox, without the categories Promotions and Social.
- Each email is one request without tools. The bot gives the sender, the subject, and the first 1,500 characters.
- The model returns one line of summary and one class: `action`, `read`, or `ignore`. If the class is not one of these, the bot uses `read`.
- The bot reads a maximum of 15 emails for each run. The report shows the others with their sender and subject only.
- Text from email never goes into the chat history.
- The bot sends no message for each new email, because the Gmail app does that. The summary is in a report or in the answer to `/mail`.
- The message shows the emails of class `action` with one line each and a button that opens the email in Gmail. For the other classes, it shows only the number.
- For email about codes, passwords, and banks, the bot shows only the sender. Code selects these by the sender and the subject before the model gets them. This list can miss an email.

### 5.8 Files

The folder is `/data/local/tmp/pocket-moe/bot`. Only user 2000 can read it.

| File | Content |
|---|---|
| `config.json` | Time offset, name servers, place for the weather, address of the engine |
| `telegram.key` | The key of the Telegram bot. Each later service also gets its own file. |
| `state.json` | Owner, jobs, notes, last Telegram message, last email |
| `checkins.jsonl` | One line for each answer |
| `page.json` | The messages on the web page |

The bot writes a new file and then renames it. So a power loss does not damage the old file.
The log has no text of messages, email, or searches.

### 5.9 Start and setup

- The boot script starts the bot in a loop, like the server. A crash thus causes a pause of 10 s.
- `tools/phone.sh update` also installs the bot.
- `tools/phone.sh secret telegram` asks for the key without showing it, and sends it to the phone. The key is not in a command line, a log, or the repository.
- `pocket-bot login` on the Mac opens the Google page. The owner gives the permission there.
- To connect the owner, the setup shows a link with a random code that works one time. The first account that opens the link is the owner. The bot ignores all other accounts.

### 5.10 Web page

Added on 2026-12-23. The owner wants the same assistant in the browser, also before there is a Telegram key.

| Approach | Advantage | Disadvantage |
|---|---|---|
| **A. The bot serves its own page on port 8766** | The engine contains no bot code. The page works without Telegram. | Two pages on two ports |
| B. The page of the engine sends its requests to the bot | One address | The engine then needs the bot, and other users of the engine get a page that does not work |
| C. One conversation for Telegram and the page | The owner can continue at the other place | Private text from the page goes to Telegram. A longer history makes each reply slower. |

The bot uses approach A.

- The bot starts without `telegram.key`. Then only the page works.
- Notes and jobs are the same at both places. Each place has its own conversation, queue entries, and Stop.
- An answer to a message goes only to the place of that message. Reminders, check-ins, and warnings go to both places.
- The system prompt is the same, so the engine reads it one time.
- `page.json` holds the last 200 messages. The conversation with the model is only in memory.
- The browser sends `POST /state` with the last version that it has. The bot answers after the next change, or after 25 s.
- The page makes elements from Markdown and never uses HTML text. It shows an address as text and not as a link.
- The page has no password, like the page of the engine. The bot listens on `127.0.0.1`, and Tailscale sends the connections to it. The checks of `Host` and of the content type stop other web pages.
- Port 8766 also prevents a second bot, which can take messages from the first one.

## 6. Security

| Risk | Protection |
|---|---|
| An email or a web page has instructions for the model | The request with this text has no tools. Code sends the result only to the owner. |
| A bad instruction goes into the history through a search answer | The tools cannot send data to a new place, except as a search text. A job needs a confirmation. |
| A person finds the bot in Telegram | Only the owner gets an answer |
| Telegram reads the chat | It can read the summaries and the calendar data. The owner accepts this for the personal account. Full email stays on the phone. For private subjects, use the web page of the bot. |
| The phone is stolen | The phone has no PIN. Remove it from Tailscale, and cancel the Telegram, Google, and Tavily keys. The README lists the steps. |

The remaining risk: an email can make its own summary wrong. The button to the original email therefore stays below each summary.

## 7. Tests

| Subject | Test |
|---|---|
| Schedules | Next time for each form, end of month, missed times, restart |
| Telegram | A local test server: messages, buttons, long text, limit errors, messages from other accounts |
| Tools | Incorrect arguments, unknown tools, two calls in one reply |
| Injection | Emails and pages with instructions. The request must have no tools, and no job may appear. |
| Page reader | Private addresses, redirections to them, large pages, incorrect HTML |
| Email | Codes, passwords, and banks do not go to the model. HTML in an email. |
| Store | A stop during each write |
| Engine | 10 requests with `keep_chat: false` do not remove the chats of the owner |

A quality check uses the real model on the Mac. It has 40 messages with the correct tool and arguments, and 20 invented emails with the correct class.

| Limit | If the result is lower |
|---|---|
| 90% correct tool and arguments | Use commands for that function |
| 80% correct class, and no missed `action` email | Show all emails without classes |

## 8. Order of work

The [roadmap](../vision.md#roadmap-bot) replaces the order of phases 2 to 4. The checks in this section stay valid.

Each phase gives a bot that the owner can use.

1. **Telegram, chat, and jobs.** First check the tool selection of the model. Then build chat, reminders, check-in, status, and the start after a reboot. Check: 3 days without a missed reminder.
2. **Web.** Search and page reading. Check: the injection tests pass.
3. **Email.** First check that the Google permission continues to work after 8 days with the status "In production". Check: the email job completes while the owner chats.
4. **Reports.** Weather, feeds, calendar, weekly report, and page watch. Check: the morning report is there at 07:00 on 5 days.

If the Google permission stops after 7 days, use a separate Gmail account. A filter in the main account sends a copy of the selected email to it. The bot then reads that account with an app password, and it cannot open the main account.

## 9. Decisions

The owner decided these items on 2026-12-22:

- Telegram shows the summaries of email. A message with only the number of emails has no use, because the Gmail app already shows it.
- The bot reads only the personal Gmail account. Work email is out of scope.
- A check-in is a question at a fixed time. The weekly report uses the answers.
- The search service is Tavily. It gets the search text.

The author decided the other items.
