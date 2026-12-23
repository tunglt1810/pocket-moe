# ADR 6: The phone runs without the Android interface

Date: 2026-12-22. Status: accepted.

## Context

The Android interface uses memory that the expert cache needs. The inner screen of the phone is broken, so the interface has little use.
But only the interface can connect the phone to a new Wi-Fi network.

## Decision

- A Magisk boot script waits until Android has internet access, and then stops the interface. It starts the server, the bot, Tailscale, and the program for the outer screen, and starts each one again after a crash.
- These programs run as the shell user (2000), not as root.
- The script restarts the phone after 5 minutes without internet access. Android then looks for a saved network.
- Tailscale runs in userspace mode and sends connections to `127.0.0.1`. The server has no key.
- The kernel limits the battery to 60%. The cable is always in, and a lower voltage makes the battery age more slowly. The price is a shorter time without power.
- `adb` listens on port 5555. A firewall rule drops all connections to this port that do not come from the phone itself, so only Tailscale can use it.

## Reasons

- The shell user can write to the folder of the programs. If root ran them, a fault in the server could give root access.
- A restart is the only method that uses the Wi-Fi code of Android. An own network manager is more code, and it needs a screen for the password.
- The Tailscale app needs the interface. Userspace mode needs no kernel support.
- The owner wants no key, because only devices of the owner are in the Tailscale network. The server accepts only an IP address or `localhost` as its name, so a web page in a browser cannot use it.
- `batt_full_capacity` alone keeps a full battery full. The script therefore also disconnects the input above the limit.
- `adbd` of Samsung does not open a port on `127.0.0.1` only, so the firewall rule is necessary. If the rule fails, the script does not open the port.
- The script restarts `adbd` before it stops the interface. After a restart without the interface, `adbd` and USB did not come back.
- A wake lock is necessary. Without it, the phone sleeps and the server stops.

## Consequences

- To save a new Wi-Fi network, the owner must open Android.
- The phone has no screen lock, because a lock stops the start without the owner. A person who has the phone has its data.
- Android does not correct the clock while the interface is off. The clock was 0.3 s different from the Mac after 2 hours. A longer test is open.
- The script uses device names of the Z Fold 3.
