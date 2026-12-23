# Run an always-on server

A [rooted](root-z-fold-3.md) Z Fold 3 can start the server by itself and turn the Android interface off. This frees memory for the model, so replies are much faster.

After each restart, the phone:

1. starts Android and connects to a Wi-Fi network that it knows
2. waits about 90 seconds, then turns the interface off
3. starts the server, Tailscale, and a status page on the outer screen
4. keeps the battery near 60%, because a full battery on a cable ages faster

If no known network is in range, Android stays on so that you can pick one.

## Set up

1. Connect the phone to your Wi-Fi. Save every network that it should use later, because this needs the Android interface.

2. Remove the screen lock. With a lock, the phone cannot start without you.

3. Copy the model if it is not on the phone, then install the programs and the boot script.

   ```sh
   tools/phone.sh push .tmp/model.pmoe
   tools/phone.sh update
   ```

4. Add [Tailscale](https://pkgs.tailscale.com/stable/#static), which gives your other devices access. Download the static `arm64` file and copy its two programs.

   ```sh
   tar xzf tailscale_VERSION_arm64.tgz
   adb shell mkdir -p /data/local/tmp/pocket-moe/ts
   adb push tailscale_VERSION_arm64/tailscale tailscale_VERSION_arm64/tailscaled /data/local/tmp/pocket-moe/ts/
   ```

5. Restart the phone with `adb reboot`. After about 3 minutes, the [status page](#the-outer-screen) appears on the outer screen.

6. Log in to Tailscale. The command prints a link to open in your browser.

   ```sh
   adb shell 'su -c "cd /data/local/tmp/pocket-moe && ts/tailscale --socket=\$PWD/ts/sock up --hostname=pocket-moe --accept-dns=false"'
   ```

   In the Tailscale admin console, turn off key expiry for the phone. Otherwise it will ask for a new login one day.

Open `http://ADDRESS:8765` on any of your devices, with the Tailscale address from the outer screen. Use the address and not the device name, because the server refuses names. The [bot](bot.md) has its own page at `http://ADDRESS:8766`.

**The server has no password.** Every device in your Tailscale network can use it. Devices on your Wi-Fi cannot, unless they are in that network too.

## The outer screen

The large word shows what the server does: `READY`, `READING` a prompt, `WRITING` a reply, `STUCK` after 5 minutes without progress, or `OFFLINE`.

The symbol in the battery shows the power:

| Symbol | Meaning |
|---|---|
| Bolt | The phone charges |
| Plug | The cable is in, but the phone does not charge. This is normal at 60% and above. |
| None | No cable. The battery turns red at 20%. |

## Buttons

| You want | Do this |
|---|---|
| Android for one start | Press Volume Down during the first 3 minutes after a restart |
| Android while the server runs | Hold Volume Down until the outer screen goes dark, about 3 seconds. The phone restarts with Android. |
| The server again | Restart the phone |
| Android until you change your mind | Get Android back, then run `adb shell touch /data/local/tmp/pocket-moe/stop`. Delete the file to undo it. |

## Work without the cable

Once Tailscale runs, `adb` also works through it, so the phone can stay on a wall charger:

```sh
adb connect ADDRESS:5555
```

If the cable is connected too, tell `adb` and `tools/phone.sh` which connection to use:

```sh
export ANDROID_SERIAL=ADDRESS:5555
```

- The port is closed on Wi-Fi. Through Tailscale, it accepts only computers that you allowed on the phone before. Such a computer has full control, including root.
- It works only while the server runs. When Android is on, use the cable.
- Copy the model over the cable. It is 22.8 GB, which takes long over Wi-Fi.
- Keep the cable for emergencies, for example when Tailscale is down.

## Battery

The phone holds its charge near 60% and then runs from the cable. If the battery is fuller, for example after Android was on, the phone uses it down to 60% first.

- **Without power**, a charge of 60% lasts about 8 hours with light use. This is an estimate, and constant replies use the battery much faster. The [bot](bot.md) tells you after 2 minutes without power.
- **To change the limit**, set `LIMIT` in `deploy/service.sh`, run `tools/phone.sh update`, and restart the phone.
- **Look at the back of the phone once a month.** If it bulges or opens, disconnect the phone and stop using it. The software cannot detect this reliably.

## Good to know

- **Lost Wi-Fi.** After about 5 minutes without internet, the phone restarts, and Android looks for a network that it knows. The server starts again when the internet is back.
- **Updates.** Run `tools/phone.sh update` again. It refuses while the server works on a reply. If the boot script changed, restart the phone too.
- **Theft.** The phone has no lock. If you lose it, remove it from your Tailscale network, and cancel the key of the [bot](bot.md).
- **Removal.** Delete the boot script with `adb shell su -c "rm /data/adb/service.d/pocket-moe.sh"`, restart the phone, and then run `tools/phone.sh clean`.
- **Other phones.** The boot script uses the screen, battery, and Wi-Fi names of the Z Fold 3. It needs changes for any other phone.

If something looks wrong, read `server.log`, `screen.log`, and `ts/tailscaled.log` in `/data/local/tmp/pocket-moe`, or `/data/adb/pocket-moe.log` for restarts.

[ADR 6](../adr/0006-phone-without-interface.md) explains why it works this way.
