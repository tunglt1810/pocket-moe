# Root a Galaxy Z Fold 3 from a Mac

This is how I rooted one `SM-F926B` from an Apple silicon Mac on 2026-12-22, without Windows or Odin. The inner screen was broken, and the outer screen was enough for every step.

> **This cannot be undone.** Unlocking erases the phone and permanently trips Samsung Knox. Samsung Wallet, Samsung Pass, and Secure Folder will never work on it again, even with the original firmware. A mistake can leave you with a phone that does not start.

Do not start if one of these is true:

- The phone is a US or Canadian model (`SM-F926U`, `U1`, `W`). Its bootloader cannot be unlocked.
- It runs One UI 8, which has no unlock option.
- You have data on it without a backup.

If the phone does not start after a bad write, you may need a Windows computer with Odin. I had none within reach and took that risk.

## Before you unlock

1. In Developer options, turn on **OEM unlocking** and **USB debugging**. Remove the screen lock.

2. Install [samloader-rs](https://github.com/topjohnwu/samloader-rs). It downloads firmware and writes it, as Odin does.

   ```sh
   cargo install --git https://github.com/topjohnwu/samloader-rs --root .tmp/samloader
   export PATH="$PWD/.tmp/samloader/bin:$PATH"
   ```

3. Check that the Mac can talk to Download Mode. This changes nothing on the phone.

   ```sh
   adb reboot download
   samloader detect
   ```

   If the phone is not found, stop here. Hold Volume Down and Power for 7 seconds to leave Download Mode.

4. Download the exact firmware that the phone runs now, for its own region. All four files (`AP`, `BL`, `CP`, `CSC`) must pass the check. My phone had this version:

   ```sh
   samloader download -m SM-F926B -r XSP -v F926BXXSJJZH3/F926BOXMJJZH3/F926BXXSJJZH3 -d .tmp/firmware
   samloader verify-md5 .tmp/firmware/*.tar.md5
   ```

5. Back up everything you want to keep.

## Unlock

1. Turn the phone off. Hold **Volume Up and Volume Down together** and plug in the cable. `adb reboot download` does not work here, because it skips the screen with the unlock option.
2. On the warning screen, **press Volume Up for a long time** and confirm. The phone erases itself.
3. Set the phone up again with an internet connection, and skip the rest.
4. Open Developer options. **OEM unlocking must be there and gray.** If it is missing, Samsung's KnoxGuard has locked the phone, so stop.

## Root

1. Install [Magisk](https://github.com/topjohnwu/Magisk/releases). I used 31.1. Copy the `AP` file to the phone.

   ```sh
   adb install Magisk-v31.1.apk
   adb push .tmp/firmware/AP_*.tar.md5 /sdcard/Download/
   ```

2. In Magisk, tap **Install**, then **Select and Patch a File**, and pick the `AP` file. Copy the result back to the Mac.

   ```sh
   mkdir -p .tmp/patched
   adb pull /sdcard/Download/magisk_patched-FILE.tar .tmp/patched/
   ```

3. Write the patched `AP` with the original `BL`, `CP`, and `CSC`. Use `CSC` and not `HOME_CSC`, because Magisk needs a second data reset.

   ```sh
   adb reboot download
   samloader flash --wait -b .tmp/firmware/BL_*.tar.md5 -a .tmp/patched/magisk_patched-*.tar \
     -c .tmp/firmware/CP_*.tar.md5 -s .tmp/firmware/CSC_*.tar.md5
   ```

4. The phone starts in recovery and asks for a data reset. Accept it, and set the phone up again.
5. Install the Magisk app again and open it. Let it finish its setup.
6. Give the shell permanent root. Magisk 31.1 does not ask for this on its own: open **Superuser**, tap **+**, and choose **Shell**. This needs a screen lock, which you can remove afterwards.
7. Check it. The answer must start with `uid=0`.

   ```sh
   adb shell su -c id
   ```

Everything in `/data/local/tmp` is gone now, so copy the model to the phone again.

## After the root

- Never write an original `boot`, `init_boot`, `recovery`, or `vbmeta` image. The phone may not start again.
- Never write firmware with a bootloader version below `J`.
- Don't install over-the-air updates. To update, patch the new `AP` file and write it with `HOME_CSC`.
- If the phone does not start, write the complete original firmware. This erases it.

Next: [run it as an always-on server](always-on.md).

Sources: [Magisk install guide](https://topjohnwu.github.io/Magisk/install.html), [a root guide for the same firmware](https://gist.github.com/soubhi8/8e61c5d21ea641a089ddafef2b777abd), and [a guide with Heimdall](https://github.com/jaso1000/Fold3-LineageOS).
