#!/bin/sh
# Copy pocket-moe to a phone and run it there.
#   tools/phone.sh push <file>...   copy files to the phone
#   tools/phone.sh run <args>...    build, copy the program, and run it with the arguments
#   tools/phone.sh update           build, then install the programs and the boot script on a rooted phone
#   tools/phone.sh secret telegram  ask for the key of the Telegram bot, and save it on the phone
#   tools/phone.sh clean            remove the folder on the phone, with the model and the Tailscale login
set -eu
cd "$(dirname "$0")/.."
DIR=/data/local/tmp/pocket-moe
TARGET=aarch64-unknown-linux-musl

# The bot needs the time zone of the owner.
config() {
    offset=$(date +%z | sed 's/..$/:&/')
    adb shell "umask 077 && mkdir -p $DIR/bot && cd $DIR/bot &&
        { [ -e config.json ] || echo '{\"utc_offset\": \"$offset\"}' > config.json; }" < /dev/null
}

command=${1:-}
[ $# -gt 0 ] && shift
case $command in
push)
    adb shell mkdir -p $DIR
    adb push "$@" $DIR/
    ;;
run)
    cargo build --release --target $TARGET
    adb shell mkdir -p $DIR
    adb push target/$TARGET/release/pocket-moe $DIR/
    adb shell "cd $DIR && ./pocket-moe $*"
    ;;
update)
    cargo build --release --workspace --target $TARGET
    adb forward tcp:8765 tcp:8765 > /dev/null
    if curl -s -m 5 http://127.0.0.1:8765/status | grep -qE '"state":"(reading|writing)"'; then
        echo "the server makes a reply now. Try again later." >&2
        exit 1
    fi
    adb push target/$TARGET/release/pocket-moe $DIR/new
    adb push target/$TARGET/release/pocket-bot $DIR/new-bot
    adb push deploy/service.sh $DIR/
    config
    # The system refuses a write to a program that runs, but it permits a new file in its place.
    # The loops of the boot script start the programs again. A new boot script needs a restart of the phone.
    adb shell "cd $DIR && chmod 755 new new-bot && mv new pocket-moe && mv new-bot pocket-bot && su -c '
        ASH_STANDALONE=1 /data/adb/magisk/busybox sh -n $DIR/service.sh &&
        cp $DIR/service.sh /data/adb/pocket-moe.new &&
        chmod 755 /data/adb/pocket-moe.new &&
        mv /data/adb/pocket-moe.new /data/adb/service.d/pocket-moe.sh &&
        { pkill -f \"^\\./pocket-(moe (serve|screen)|bot)\"; true; }'"
    ;;
secret)
    [ "${1:-}" = telegram ] || { echo "the only name is: telegram" >&2; exit 2; }
    config
    printf 'Key from @BotFather (the text stays hidden): ' >&2
    trap 'stty echo' EXIT
    stty -echo
    read -r key
    stty echo
    echo >&2
    [ -n "$key" ] || { echo "the key is empty, so nothing changed" >&2; exit 2; }
    # The key goes through standard input, so no list of processes shows it.
    printf %s "$key" | adb shell "umask 077 && cd $DIR/bot &&
        cat > telegram.key.new && mv telegram.key.new telegram.key && rm -f bot.log
        pkill -f '^\./pocket-bot'; true"
    echo "Saved. The bot starts in some seconds." >&2
    for _ in $(seq 20); do
        sleep 2
        adb shell "cat $DIR/bot/bot.log 2> /dev/null" | grep . && exit 0
    done
    echo "The bot wrote nothing. If the boot script is new, restart the phone, and then read $DIR/bot/bot.log." >&2
    exit 1
    ;;
clean)
    adb shell rm -rf $DIR
    ;;
*)
    sed -n '2,7s/^# \{0,1\}//p' "$0"
    exit 2
    ;;
esac
