# Always-on phone: open work

The root, the boot script, Tailscale, and the outer screen work. The [guide](../guides/always-on.md) describes them, and [ADR 6](../adr/0006-phone-without-interface.md) gives the reasons.

Rules:

- Do not change a phone setting without the OK of the owner.
- Do not measure speed while other work runs on the phone.

## Steps

1. **Battery.** Let the phone run on power for 2 hours after the battery reaches 60%.
   Check: the level stays at or below 60%.
2. **Wi-Fi.** Turn the router off for 10 minutes and on again.
   Check: the server answers through Tailscale without help.
3. **24-hour run.** Send requests as a bot does. Record clock limits, temperatures, memory, and errors.
   Check: one process answers all requests, swap stays 0, and the battery stays below 45 °C.
4. Move the results to the measurements, and lasting decisions to an ADR. Delete this plan.
