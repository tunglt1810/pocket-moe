# Vision and roadmap

**Turn a phone that you no longer use into a private assistant that is always on.** You choose a model that fits the phone. The bot does the slow work before you need the result.

Today this works on one phone, a Galaxy Z Fold 3, with one model. This page describes how it can grow. Nothing below is a promise, and the phones and models without a test result are only candidates.

## Three parts that can change separately

| Part | Job | Today | Goal |
|---|---|---|---|
| Bot | Chat, reminders, reports | Works with the pocket-moe server only | Works with any server that has the OpenAI chat API |
| Model server | Runs the model | One model, built into the engine | The model that fits the phone |
| Phone profile | Boot, battery, screen, network | Values of the Z Fold 3, spread over the scripts and the code | One small file for each phone |

The bot is what you use every day, so it must not depend on one phone or one model.

### Two ways to run a model

- **The model is larger than the memory:** use the pocket-moe engine. It reads the parts of a mixture-of-experts model from flash, and this is what it is good at.
- **The model fits in memory:** use the server of [llama.cpp](https://github.com/ggml-org/llama.cpp). It already runs many small models. Writing each of them again in our engine is a lot of work for little gain.

The engine stays small. It gets a second model only if a test shows that it beats llama.cpp on the same phone.

## Which model for which phone

| Memory of the phone | Model | File size | State |
|---|---|---|---|
| 12 GB or more | [Qwen4-35B-A3B](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone) with our engine | 22.8 GB | Tested on the Z Fold 3 |
| 12 GB or more | [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF), 4-bit | 9.1 GB | Candidate, tight fit |
| 8 GB | [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf), 4-bit | 5.2 GB | Candidate |
| 6 GB | [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf), 4-bit | 3.4 GB | Candidate |

All four have the Apache 2.0 license.

### How a model is chosen

Three steps, from cheap to expensive. A model that fails one step does not go to the next.

| Step | Question | Tool | Where |
|---|---|---|---|
| 1. Filter | Does it fit in memory? | [llmfit](https://github.com/AlexsJones/llmfit), with the memory of the phone set by hand | Computer |
| 2. Quality | Does it select the correct tool in at least 90% of the messages? | `bot/eval` | Computer |
| 3. Real use | How fast is it, and does it answer for 30 minutes without a crash or swap? | `llama-bench` or `pocket-moe bench`, then a long run | Phone |

A candidate becomes supported when it passes step 3 and its speed is in the [measurements](research/measurements.md).

Use llmfit only as a filter. Its speeds are estimates, and it does not know that our engine reads experts from flash, so it can misjudge a model like Qwen4-35B-A3B.

`bot/eval` tests only the choice of a tool. Email summaries and reports need their own test cases when the bot gets these functions.

## Roadmap: phones and models

1. **Free the bot from our server.** Two things break with other servers today. The bot reads `/status`, which only our server has. It also expects a tool call in one piece, but other servers can send it in several.
   Done when the bot passes its tool test with llama.cpp on the Mac.
2. **Test the small models.** Take the three candidates through steps 2 and 3 above, with the Z Fold 3 as the phone.
   Done when the table above has results, or a candidate is gone from it.
3. **Check a phone.** `tools/phone.sh check` reads the memory, free storage, processor features, and flash speed. It then names a model and its settings.
   Done when it chooses the tested settings on the Z Fold 3.
4. **Phone profiles.** Move the values of the Z Fold 3 into one file. Without a profile, the server and the bot still run, but the outer screen, the battery limit, and the start without Android do not.
   Done when the Z Fold 3 works as before with its own profile.
5. **A second phone.** This needs a person who has one. Only then do we know if steps 3 and 4 are right. After that, a short guide or an agent skill can help other people add their phone.

## Roadmap: bot

A slow model is good at work that can wait. So the bot first gets jobs that run while you sleep, and then the ones where you wait for the answer.

| Step | You get | Needs | Done when |
|---|---|---|---|
| 1. Finish the base | Reminders and check-ins in Telegram | A Telegram key | No reminder is missed in 3 days |
| 2. Honest answers | The bot no longer claims that it can read email or the weather | Nothing | It names only real functions, and the tool test still passes |
| 3. Morning report | Weather, news feeds, calendar, and yesterday's check-ins in one message | Nothing. A calendar needs its private address. | The report arrives on time on 5 days |
| 4. Web | Answers with sources, and a summary of a link that you send | A Tavily key | The tests with hostile pages pass |
| 5. Email | A short list of the email that needs you, also in the morning report | Read permission for Gmail | No important email is missed in a week |
| 6. Watch and review | A message when a page changes, and a weekly review of your check-ins | Nothing | Both run for 2 weeks without help |

The [bot design](specs/2026-12-22-bot-design.md) has the details. This order changes one thing: the morning report comes before web search and email, because it needs no account and works well with a slow model.

**Later, if there is a need:** photos, voice messages, and search in your notes. Each needs a second model in memory.

**Not planned:** sending email, payments, shell commands, and more than one user. A mistake there costs more than the function is worth.

## What does not change

- Your text stays on the phone, except what you send through Telegram, a web search, or another service that you connect.
- The bot asks before it creates a job, and it cannot act on instructions in an email or a web page.
- A number in the documents comes from a test, or the text says that it is an estimate.
