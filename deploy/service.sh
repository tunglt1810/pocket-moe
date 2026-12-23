#!/system/bin/sh
# Magisk runs this file from /data/adb/service.d at each boot.
DIR=/data/local/tmp/pocket-moe
BUSYBOX=/data/adb/magisk/busybox
LOG=/data/adb/pocket-moe.log
KEEP=/data/adb/pocket-moe.keep
# $KEEP keeps the interface for one boot. The first Volume Down before the
# interface stops makes it, and so does a long press after that.
[ -e $KEEP ] && rm $KEEP && exit 0
timeout 180 getevent -lq | grep -m1 -q 'KEY_VOLUMEDOWN *DOWN' &&
    [ "$(getprop init.svc.zygote)" = running ] && touch $KEEP &
until [ "$(getprop sys.boot_completed)" = 1 ]; do sleep 2; done
sleep 90
[ -e $KEEP ] && rm $KEEP && exit 0
[ -e $DIR/stop ] && exit 0

address() { ip -4 addr show wlan0 | awk '/inet / {sub("/.*", "", $2); print $2}'; }
# Test the Internet, not the router: some routers do not answer, and a network
# without Internet is of no use to the bot.
online() { ping -c 3 -W 5 1.1.1.1 > /dev/null 2>&1 || ping -c 3 -W 5 8.8.8.8 > /dev/null 2>&1; }
# Android renews the address lease only while the interface runs. Ask the same
# server for the same address, so that no other device gets it.
renew() {
    a=$(address)
    $BUSYBOX udhcpc -i wlan0 -n -q -t 3 -r "$a" -s /system/bin/true 2>&1 | grep -q "lease of $a obtained"
}

# The kernel stops the charge at this level, but then the cable supplies the phone
# and a full battery stays full. So limit_charge disconnects the input above it.
# The cable is always in. A lower level means a lower voltage, and the battery ages more slowly.
LIMIT=60
BATTERY=/sys/class/power_supply/battery
limit_charge() {
    [ "$(cat $BATTERY/capacity)" -gt $LIMIT ] && echo 1 > $BATTERY/batt_slate_mode || echo 0 > $BATTERY/batt_slate_mode
}
echo $LIMIT > $BATTERY/batt_full_capacity

# Only Android can select a saved network. If none is in range, keep the
# interface, so that the owner can select a network on the outer screen.
until online; do limit_charge; sleep 30; done
[ -e $KEEP ] && rm $KEEP && exit 0
# Tailscale sends connections to 127.0.0.1, so adb works there too. Close the port for
# all networks first, because adbd of Samsung cannot listen on 127.0.0.1 only.
# Do this now: without Android, adbd does not start again, and USB stops too.
if iptables -w -I INPUT ! -i lo -p tcp --dport 5555 -j DROP && ip6tables -w -I INPUT ! -i lo -p tcp --dport 5555 -j DROP; then
    setprop service.adb.listen_addrs tcp:5555
    setprop ctl.restart adbd
    sleep 10
fi
echo "$(date) stop the interface" >> $LOG
# Without a wake lock the phone sleeps, and the server with it.
echo pocket-moe > /sys/power/wake_lock
stop
echo -1000 > /proc/self/oom_score_adj
cd $DIR
# The shell user can write to $DIR, so the server must not run as root.
# If the memory is full, the kernel must stop the server. If it can stop nothing, the phone restarts.
# A full chat uses 645 MB, so more chats or a larger cache do not fit.
while true; do
    su 2000 -c 'echo 1000 > /proc/self/oom_score_adj; ./pocket-moe serve model.pmoe --cache-mb 5000 --chats 2 >> server.log 2>&1'
    sleep 10
done &

while true; do
    su 2000 -c './pocket-bot bot >> bot/bot.log 2>&1'
    sleep 10
done &

# The Tailscale app needs Android. This mode sends connections from the private
# network to the same port on 127.0.0.1, so the server stays closed to the Wi-Fi.
tailscale() { su 2000 -c "timeout 10 ts/tailscale --socket=$DIR/ts/sock $*" 2> /dev/null; }
rm -f tailscale.ip
while true; do
    su 2000 -c "HOME=$DIR/ts SSL_CERT_DIR=/system/etc/security/cacerts ts/tailscaled --tun=userspace-networking --statedir=$DIR/ts --socket=$DIR/ts/sock --port=41641 > ts/tailscaled.log 2>&1"
    sleep 10
done &
while sleep 20; do
    if tailscale status --json --peers=false | grep -q '"Online": true'; then
        su 2000 -c "ts/tailscale --socket=$DIR/ts/sock ip -4 > tailscale.ip"
    else
        rm -f tailscale.ip
    fi
done &

# Only one program can control the screen.
setprop ctl.stop vendor.qti.hardware.display.composer
echo 40 > /sys/class/backlight/panel1-backlight/brightness
while true; do
    su 2000 -c './pocket-moe screen > screen.log 2>&1'
    sleep 10
done &

keys=$(getevent -lp 2> /dev/null | awk '/^add device/ {d = $NF} /KEY_VOLUMEDOWN/ {print d; exit}')
getevent -lq "$keys" | while read -r _ key state; do
    [ "$key $state" = "KEY_VOLUMEDOWN DOWN" ] || continue
    read -r _
    # No event for 3 seconds: the key is still down. The restart takes some seconds
    # more, so the dark screen shows that the phone accepted the key.
    read -r -t 3 _ || { echo 0 > /sys/class/backlight/panel1-backlight/brightness; touch $KEEP; reboot; }
done &

# Android limits the clock of a hot phone. Without Android, nothing removes this limit.
# The kernel has its own protection from heat.
echo -1 > /sys/power/cpufreq_max_limit

# A reboot brings back Android, which connects to a saved network again.
fails=0
minutes=0
due=0
while sleep 60; do
    limit_charge
    minutes=$((minutes + 1))
    [ $((minutes % 20)) = 0 ] && due=1
    [ $due = 1 ] && renew && due=0
    if [ $due = 0 ] && online; then fails=0; else fails=$((fails + 1)); fi
    [ $fails -ge 5 ] && echo "$(date) reboot: no network" >> $LOG && reboot
done
